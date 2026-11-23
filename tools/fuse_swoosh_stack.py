"""图手术 叠加方案（conv 全融合 + FFN B 方案切两刀）：
- 4 个 12 节点 conv SwooshR 簇 → com.xasr:SwooshR 单节点（整段 exp/log 一起吃，已 100% 逐位）
- 57 个 10 节点 FFN SwooshL 簇 → SwooshPreFfn + Exp/Add/Log(ORT 原核) + SwooshPostFfn
- 38 个 softplus 簇保持原样
其余与 fuse_swoosh_phase2.py 一致（含空簇符号秩 value_info，破解 ORT 加载期形状壁垒）。
用法：python fuse_swoosh_stack.py
"""
import onnx, json, sys, collections
from onnx import helper, shape_inference

sys.path.insert(0, r'D:\desktop\加速推理框架\tools')
from fuse_swoosh_phase2 import const_input, fuse_ffn

MODEL = r'D:\desktop\加速推理框架\models_1920_int8\sim\encoder.onnx'
CLUSTERS = r'D:\desktop\加速推理框架\work_kernel\swoosh_full.json'
OUT = r'D:\desktop\加速推理框架\work_kernel\models\enc_stack.onnx'


def fuse_conv_r(c, idx_of, remove_names, insert_pos):
    nodes = c['nodes']; consts = c['consts']
    x = c['ext_in'][0]; out = c['ext_out'][0]
    exp_out = next(n['out'][0] for n in nodes if n['op'] == 'Exp')
    p = {}
    for n in nodes:
        if n['op'] == 'Sub' and x in n['in']:
            p['c0'] = const_input(n, consts)
        if n['op'] == 'Mul' and x in n['in']:
            p['k4'] = const_input(n, consts)
        if n['op'] == 'Max':
            p['k1'] = const_input(n, consts)
        if n['op'] == 'Add' and exp_out in n['in']:
            p['k0'] = const_input(n, consts)
        if out in n['out']:
            p['c5'] = const_input(n, consts)
    assert all(p.get(k) is not None for k in ('c0', 'k1', 'k0', 'k4', 'c5')), f'{c["anchor"]} 常量不全: {p}'
    nn = helper.make_node('SwooshR', inputs=[x], outputs=[out], name=c['anchor'] + '_fused',
                          domain='com.xasr', c0=p['c0'], k1=p['k1'], k0=p['k0'], k4=p['k4'], c5=p['c5'])
    names = {n['name'] for n in nodes}
    remove_names |= names
    insert_pos.setdefault(min(idx_of[nm] for nm in names), []).append(nn)


def main():
    clusters = json.load(open(CLUSTERS, encoding='utf-8'))
    conv = [c for c in clusters if c['n_nodes'] == 12]
    ffn = [c for c in clusters if c['n_nodes'] == 10]
    softplus = [c for c in clusters if c['n_nodes'] == 4]
    print(f'叠加方案: conv(SwooshR)={len(conv)} ffn(Pre/Post)={len(ffn)} softplus跳过={len(softplus)}')
    m = onnx.load(MODEL, load_external_data=False)
    print('推断原始模型形状...')
    m_inf = shape_inference.infer_shapes(m, strict_mode=False, data_prop=True)
    vi_map = {vi.name: vi for vi in m_inf.graph.value_info}

    def final_concrete(c):
        v = vi_map.get(c['ext_out'][1])
        if not v or not v.type.tensor_type.shape.dim:
            return False
        return all(d.HasField('dim_value') for d in v.type.tensor_type.shape.dim)

    ffn_all = ffn
    g = m.graph
    orig = list(g.node)
    idx_of = {n.name: i for i, n in enumerate(orig)}
    remove_names = set(); insert_pos = {}
    for c in conv:
        fuse_conv_r(c, idx_of, remove_names, insert_pos)
    for c in ffn:
        fuse_ffn(c, idx_of, remove_names, insert_pos)
    rebuilt = []
    for i, n in enumerate(orig):
        if i in insert_pos:
            rebuilt.extend(insert_pos[i])
        if n.name in remove_names:
            continue
        rebuilt.append(n)
    del g.node[:]
    g.node.extend(rebuilt)
    if not any(o.domain == 'com.xasr' for o in m.opset_import):
        m.opset_import.append(helper.make_opsetid('com.xasr', 1))
    print(f'移除 {len(remove_names)} 节点，新增 SwooshR×{len(conv)} + Pre/Post×{len(ffn)*2}')

    init_names = {i.name for i in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    cons = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            cons[i].append(n)
    g_vi = {v.name: v for v in g.value_info}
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
        shape = [f'{nm}#0', 1, f'{nm}#2'] if rank3 else []
        nv = helper.make_tensor_value_info(nm, elem, shape)
        if nm in g_vi:
            g.value_info.remove(g_vi[nm])
        g.value_info.append(nv)
        g_vi[nm] = nv
        fixed += 1

    for c in ffn_all:
        if final_concrete(c):
            continue
        names = set(c['ext_in']) | set(c['ext_out'])
        for n in c['nodes']:
            names.update(n['in']); names.update(n['out'])
        cast_n = prod.get(c['ext_in'][1])
        if cast_n is not None and cast_n.op_type == 'Cast':
            names.add(cast_n.input[0])
        wn = prod.get(c['ext_in'][2])
        if wn is not None:
            names.update(wn.input); names.update(wn.output)
        for cn in cons.get(c['ext_out'][1], []):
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
