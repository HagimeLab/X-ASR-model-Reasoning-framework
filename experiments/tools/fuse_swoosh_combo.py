"""图手术 组合方案（最稳 + 最融合）：
- 4 个 conv 簇 → SwooshPre + ORT Exp/Add/Log + SwooshPost（B 方案路径，encoder 逐位已验证）
- 57 个 FFN 簇 → SwooshLFull 单 pass（吸收 Where/Equal，encoder 逐位已验证）
两块都单独证明逐位，组合应保持 100% 逐位；custom 节点数 8 + 57 = 65（B 方案为 122）。
用法：python fuse_swoosh_combo.py
"""
import onnx, json, sys, collections
from onnx import helper, shape_inference

sys.path.insert(0, r'D:\desktop\加速推理框架\tools')
from fuse_swoosh_phase2 import const_input, fuse_conv

MODEL = r'D:\desktop\加速推理框架\models_1920_int8\sim\encoder.onnx'
CLUSTERS = r'D:\desktop\加速推理框架\work_kernel\swoosh_full.json'
OUT = r'D:\desktop\加速推理框架\work_kernel\models\enc_combo.onnx'


def main():
    clusters = json.load(open(CLUSTERS, encoding='utf-8'))
    conv = [c for c in clusters if c['n_nodes'] == 12]
    ffn = [c for c in clusters if c['n_nodes'] == 10]
    m = onnx.load(MODEL, load_external_data=False)
    mi = shape_inference.infer_shapes(m, strict_mode=False, data_prop=True)
    vi_map = {v.name: v for v in mi.graph.value_info}
    g = m.graph
    orig = list(g.node)
    idx_of = {n.name: i for i, n in enumerate(orig)}
    prod = {o: n for n in orig for o in n.output}
    cons = collections.defaultdict(list)
    for n in orig:
        for i in n.input:
            cons[i].append(n)
    remove = set(); insert = {}
    for c in conv:
        fuse_conv(c, idx_of, remove, insert)
    empty = []
    for c in ffn:
        nodes = c['nodes']; consts = c['consts']
        scale_in, quant_cast, _where_in = c['ext_in']
        l, final, z = c['ext_out']
        by = {}
        for n in nodes:
            by.setdefault(n['op'], []).append(n)
        exp_n = by['Exp'][0]
        sub_z = next(n for n in by['Sub'] if n['out'][0] == z)
        mul_sw = next(n for n in by['Mul'] if n['out'][0] not in c['ext_out']
                      and const_input(n, consts) is not None
                      and scale_in not in n['in'] and quant_cast not in n['in'])
        sub_2 = next(n for n in nodes if n['out'][0] == final)
        bias_name = next(x for n in nodes for x in n['in'] if x.endswith('in_proj.bias'))
        mul1 = next(n for n in by['Mul'] if scale_in in n['in'])
        scale_const_name = next(x for x in mul1['in'] if x != scale_in)
        p = dict(scale_const=float(consts[scale_const_name][0]) if isinstance(consts[scale_const_name], list)
                 else float(consts[scale_const_name]),
                 c0=const_input(sub_z, consts), k4=const_input(mul_sw, consts),
                 c5=const_input(sub_2, consts))
        where_n = next(n for n in cons[l] if n.op_type == 'Where')
        equal_n = next(n for n in cons[l] if n.op_type == 'Equal')
        const2_n = next((prod[i] for i in equal_n.input if i in prod and prod[i].op_type == 'Constant'), None)
        nn = helper.make_node('SwooshLFull', [quant_cast, scale_in, bias_name], [final],
                              name=c['anchor'] + '_lfull', domain='com.xasr', **p)
        names = {n['name'] for n in nodes} | {where_n.name, equal_n.name}
        if const2_n is not None and all(cn.name == equal_n.name for cn in cons[const2_n.output[0]]):
            names.add(const2_n.name)
        remove |= names
        insert.setdefault(idx_of[exp_n['name']], []).append(nn)
        v = vi_map.get(final)
        if not (v and v.type.tensor_type.shape.dim and all(d.HasField('dim_value') for d in v.type.tensor_type.shape.dim)):
            empty.append((c, quant_cast, final))
    rebuilt = []
    for i, n in enumerate(orig):
        if i in insert:
            rebuilt.extend(insert[i])
        if n.name in remove:
            continue
        rebuilt.append(n)
    del g.node[:]; g.node.extend(rebuilt)
    if not any(o.domain == 'com.xasr' for o in m.opset_import):
        m.opset_import.append(helper.make_opsetid('com.xasr', 1))
    print(f'conv Pre/Post={len(conv)} FFN SwooshLFull={len(ffn)} 删 {len(remove)} 节点 空簇={len(empty)}')

    g_vi = {v.name: v for v in g.value_info}
    prod2 = {o: n for n in g.node for o in n.output}
    cons2 = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            cons2[i].append(n)
    init_names = {i.name for i in g.initializer}
    fixed = 0

    def set_sym(nm, rank3=True):
        nonlocal fixed
        if nm in init_names:
            return
        cur = g_vi.get(nm)
        if cur is not None and cur.type.tensor_type.shape.dim:
            return
        elem = cur.type.tensor_type.elem_type if cur is not None else (
            onnx.TensorProto.UINT8 if nm.endswith('_quantized') else onnx.TensorProto.FLOAT)
        nv = helper.make_tensor_value_info(nm, elem, [f'{nm}#0', 1, f'{nm}#2'] if rank3 else [])
        if nm in g_vi:
            g.value_info.remove(g_vi[nm])
        g.value_info.append(nv); g_vi[nm] = nv; fixed += 1

    for c, qc, final in empty:
        names = {qc, final}
        cast_n = prod2.get(qc)
        if cast_n is not None and cast_n.op_type == 'Cast':
            names.add(cast_n.input[0])
        for cn in cons2.get(final, []):
            if cn.op_type == 'DynamicQuantizeLinear':
                names.update(cn.input); names.update(cn.output)
        for nm in names:
            set_sym(nm, rank3=not (nm.endswith('_scale') or nm.endswith('_zero_point')))
    print(f'空簇符号秩 value_info: {fixed}')
    onnx.checker.check_model(m)
    onnx.save(m, OUT)
    print('已保存', OUT)


if __name__ == '__main__':
    main()
