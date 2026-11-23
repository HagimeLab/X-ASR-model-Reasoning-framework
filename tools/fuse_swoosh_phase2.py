"""图手术 Phase2 B 方案：从原始 encoder 同时融合
- 4 个 12 节点 conv SwooshR 簇 → SwooshPre + Exp/Add/Log + SwooshPost
- 57 个 10 节点 FFN SwooshL 簇（含反量化）→ SwooshPreFfn + Exp/Add/Log + SwooshPostFfn
- 38 个 4 节点 softplus 簇：跳过（仅孤立 Sub，B 方案无融合增益）
Exp/Add/Log 保留 ORT 原核 → 逐位一致。复用原内部张量名免改线。
用法：python fuse_swoosh_phase2.py
"""
import onnx, json, sys, collections
from onnx import helper, shape_inference

MODEL = r'D:\desktop\加速推理框架\models_1920_int8\sim\encoder.onnx'
CLUSTERS = r'D:\desktop\加速推理框架\work_kernel\swoosh_full.json'
OUT = r'D:\desktop\加速推理框架\work_kernel\models\enc_hybrid2.onnx'


def scalar(v):
    if isinstance(v, list):
        assert len(v) == 1
        return float(v[0])
    return float(v)


def const_input(n, consts):
    for i in n['in']:
        if i in consts:
            return scalar(consts[i])
    return None


def other_input(n, known):
    return next(i for i in n['in'] if i != known)


def fuse_conv(c, idx_of, remove_names, insert_pos):
    nodes = c['nodes']; consts = c['consts']
    x = c['ext_in'][0]; final_out = c['ext_out'][0]
    by_op = {}
    for n in nodes:
        by_op.setdefault(n['op'], []).append(n)
    neg_n = by_op['Neg'][0]; max_n = by_op['Max'][0]
    mul_n = next(n for n in by_op['Mul'] if x in n['in'])
    exp_n = by_op['Exp'][0]; exp_out = exp_n['out'][0]
    add_n = next(n for n in by_op['Add'] if exp_out in n['in'])
    log_n = by_op['Log'][0]
    add1_n = next(n for n in by_op['Add'] if exp_out not in n['in'])
    sub_n = next(n for n in by_op['Sub'] if x in n['in'])
    sub3_n = next(n for n in nodes if final_out in n['out'])
    neg_out, max_out, mul_out = neg_n['out'][0], max_n['out'][0], mul_n['out'][0]
    log_out = log_n['out'][0]
    c0 = const_input(sub_n, consts); k1 = const_input(max_n, consts)
    k4 = const_input(mul_n, consts); c5 = const_input(sub3_n, consts)
    keep = {exp_n['name'], add_n['name'], log_n['name']}
    names = {n['name'] for n in nodes}
    remove_names |= (names - keep)
    pre = helper.make_node('SwooshPre', inputs=[x], outputs=[neg_out, max_out, mul_out],
                           name=c['anchor'] + '_pre', domain='com.xasr', c0=c0, k1=k1, k4=k4)
    post = helper.make_node('SwooshPost', inputs=[max_out, log_out, mul_out], outputs=[final_out],
                            name=c['anchor'] + '_post', domain='com.xasr', c5=c5)
    insert_pos.setdefault(min(idx_of[nm] for nm in names), []).append(pre)
    insert_pos.setdefault(idx_of[add1_n['name']], []).append(post)


def fuse_ffn(c, idx_of, remove_names, insert_pos):
    nodes = c['nodes']; consts = c['consts']
    scale_in, quant_cast, where_in = c['ext_in']
    by_op = {}
    for n in nodes:
        by_op.setdefault(n['op'], []).append(n)
    exp_n = by_op['Exp'][0]; exp_out = exp_n['out'][0]
    add_k0 = next(n for n in by_op['Add'] if exp_out in n['in'])
    log_n = by_op['Log'][0]
    mul1 = next(n for n in by_op['Mul'] if scale_in in n['in'])
    mul2 = next(n for n in by_op['Mul'] if quant_cast in n['in'])
    mul1_out = mul1['out'][0]; mul2_out = mul2['out'][0]
    add_bias = next(n for n in by_op['Add'] if mul2_out in n['in'])
    y = add_bias['out'][0]
    bias_name = other_input(add_bias, mul2_out)
    scale_const_name = other_input(mul1, scale_in)
    scale_const = scalar(consts[scale_const_name])
    sub_z = next(n for n in by_op['Sub'] if y in n['in'] and n['out'][0] in c['ext_out'])
    mul_sw = next(n for n in by_op['Mul'] if y in n['in'])
    sub_1 = next(n for n in by_op['Sub'] if where_in in n['in'])
    sub_2 = next(n for n in by_op['Sub'] if n['out'][0] in c['ext_out'] and n is not sub_z)
    z_out = sub_z['out'][0]; mul_out = mul_sw['out'][0]; final_out = sub_2['out'][0]
    c0 = const_input(sub_z, consts); k4 = const_input(mul_sw, consts); c5 = const_input(sub_2, consts)
    assert all(v is not None for v in (c0, k4, c5)), f'{c["anchor"]} FFN 常量缺失'
    keep = {exp_n['name'], add_k0['name'], log_n['name']}
    names = {n['name'] for n in nodes}
    remove_names |= (names - keep)
    pre = helper.make_node('SwooshPreFfn', inputs=[quant_cast, scale_in, bias_name],
                           outputs=[z_out, mul_out], name=c['anchor'] + '_preffn',
                           domain='com.xasr', scale_const=scale_const, c0=c0, k4=k4)
    post = helper.make_node('SwooshPostFfn', inputs=[where_in, mul_out], outputs=[final_out],
                            name=c['anchor'] + '_postffn', domain='com.xasr', c5=c5)
    insert_pos.setdefault(idx_of[exp_n['name']], []).append(pre)
    insert_pos.setdefault(idx_of[sub_1['name']], []).append(post)


def main():
    clusters = json.load(open(CLUSTERS, encoding='utf-8'))
    conv = [c for c in clusters if c['n_nodes'] == 12]
    ffn = [c for c in clusters if c['n_nodes'] == 10]
    softplus = [c for c in clusters if c['n_nodes'] == 4]
    print(f'Phase2 B 方案: conv={len(conv)} ffn={len(ffn)} softplus跳过={len(softplus)}')
    m = onnx.load(MODEL, load_external_data=False)
    # 原始模型形状推断：ORT 加载期不透传 custom op 输出形状，需显式 value_info，
    # 否则下游 DynamicQuantizeLinear/MatMulInteger 见 rank-0 报错。复用原张量名→形状不变。
    print('推断原始模型形状...')
    m_inf = shape_inference.infer_shapes(m, strict_mode=False, data_prop=True)
    vi_map = {vi.name: vi for vi in m_inf.graph.value_info}
    def final_concrete(c):
        v = vi_map.get(c['ext_out'][1])
        if not v or not v.type.tensor_type.shape.dim:
            return False
        return all(d.HasField('dim_value') for d in v.type.tensor_type.shape.dim)
    ffn_all = ffn
    # 默认全融合 57 FFN 簇 + 空簇符号秩提示（破解 ORT 加载期形状推断壁垒，逐位一致）。
    # --partial：仅融合 25 具体簇（旧保守版，留 32 空簇 ORT 原核）。
    fuse_all = '--partial' not in sys.argv
    if not fuse_all:
        ffn = [c for c in ffn if final_concrete(c)]
    print(f'FFN 融合={len(ffn)} 跳过={len(ffn_all)-len(ffn)}（全融合={fuse_all}）')
    g = m.graph
    orig = list(g.node)
    idx_of = {n.name: i for i, n in enumerate(orig)}
    remove_names = set(); insert_pos = {}
    for c in conv:
        fuse_conv(c, idx_of, remove_names, insert_pos)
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
    n_pre = len(conv) + len(ffn)
    print(f'移除 {len(remove_names)} 算术节点，新增 {n_pre*2} 个 Pre/Post，保留 {n_pre*3} 个 Exp/Add/Log')
    if fuse_all:
        # 空簇（value_info 全符号化，依赖运行时 processed_lens）补"秩 3 符号维"value_info：
        # ORT 加载期 MatMulInteger 报错是 rank-0（秩未知）非维值；custom op infer_shape 透传
        # 秩 3→下游秩校验过，各维独立符号名避免假相等约束，符号维广播延迟运行时→无边界冲突。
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
    out = OUT if fuse_all else OUT.replace('.onnx', '_partial.onnx')
    onnx.save(m, out)
    print('已保存', out)


if __name__ == '__main__':
    main()