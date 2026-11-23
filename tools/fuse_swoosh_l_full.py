"""A 方案全融合图手术：conv SwooshR 单 pass + FFN SwooshLFull 单 pass（吸收 Where/Equal）。
FFN SwooshLFull：3 入 quant_cast/scale_in/bias → 1 出 final，吸收 10 簇节点 + Where + Equal + Constant_2。
exp/log 用 custom NEON（非 MLAS 逐位）→ 精度差预期（log 壁垒），本脚本验证形状壁垒是否被符号秩破解 + 测速。
空簇（value_info 全符号化）补秩 3 符号维 value_info（同 B 方案解法）。
用法：python fuse_swoosh_l_full.py  → work_kernel/models/enc_afull.onnx
"""
import onnx, json, sys, collections
from onnx import helper, shape_inference

MODEL = r'D:\desktop\加速推理框架\models_1920_int8\sim\encoder.onnx'
CLUSTERS = r'D:\desktop\加速推理框架\work_kernel\swoosh_full.json'
OUT = r'D:\desktop\加速推理框架\work_kernel\models\enc_afull.onnx'


def scalar(v):
    return float(v[0]) if isinstance(v, list) else float(v)


def const_input(n, consts):
    for i in n['in']:
        if i in consts:
            return scalar(consts[i])
    return None


def main():
    ffn_only = '--ffn-only' in sys.argv  # 只融合 57 FFN（conv 保持 ORT 原样，验证 conv 是否漂移源）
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
    # conv SwooshR 单 pass
    for c in ([] if ffn_only else conv):
        nodes = c['nodes']; consts = c['consts']; x = c['ext_in'][0]; out = c['ext_out'][0]
        by = {}
        for n in nodes:
            by.setdefault(n['op'], []).append(n)
        exp_out = by['Exp'][0]['out'][0]
        sub_x = next(n for n in by['Sub'] if x in n['in'])
        mul_x = next(n for n in by['Mul'] if x in n['in'])
        sub_out = next(n for n in nodes if out in n['out'])
        p = dict(c0=const_input(sub_x, consts), k1=const_input(by['Max'][0], consts),
                 k0=const_input(next(n for n in by['Add'] if exp_out in n['in']), consts),
                 k4=const_input(mul_x, consts), c5=const_input(sub_out, consts))
        nn = helper.make_node('SwooshR', [x], [out], name=c['anchor'] + '_afull', domain='com.xasr', **p)
        names = {n['name'] for n in nodes}
        remove |= names
        insert.setdefault(min(idx_of[nm] for nm in names), []).append(nn)
    # FFN SwooshLFull 单 pass（吸收 Where/Equal/Constant_2）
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
        mul_sw = next(n for n in by['Mul'] if n['out'][0] not in c['ext_out'] and const_input(n, consts) is not None and scale_in not in n['in'] and quant_cast not in n['in'])
        sub_2 = next(n for n in nodes if n['out'][0] == final)
        bias_name = next(x for n in nodes for x in n['in'] if x.endswith('in_proj.bias'))
        # scale_const：Mul1 的常量输入
        mul1 = next(n for n in by['Mul'] if scale_in in n['in'])
        scale_const_name = next(x for x in mul1['in'] if x != scale_in)
        p = dict(scale_const=scalar(consts[scale_const_name]), c0=const_input(sub_z, consts),
                 k4=const_input(mul_sw, consts), c5=const_input(sub_2, consts))
        # Where/Equal/Constant_2 节点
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
    print(f'conv SwooshR={0 if ffn_only else len(conv)} FFN SwooshLFull={len(ffn)} 删 {len(remove)} 节点 空簇={len(empty)}')
    # 空簇符号秩 value_info（SwooshLFull input[0]=quant_cast，output=final→DQL）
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
    out = OUT.replace('.onnx', '_ffn.onnx') if ffn_only else OUT
    onnx.save(m, out)
    print('已保存', out)


if __name__ == '__main__':
    main()