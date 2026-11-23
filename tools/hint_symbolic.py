"""给全 57 簇融合模型的空簇补"秩 3 符号维"value_info。
ORT 加载期 MatMulInteger 报错是 rank-0（秩未知），非维值。空簇形状依赖运行时
processed_lens（流式动态），不能钉具体维。给空簇局部链张量设秩 3、各维独立符号名
（避免假相等约束），custom op infer_shape 透传秩 3→下游秩校验过，符号维广播延迟运行时。
用法：python hint_symbolic.py  （读 enc_hybrid2_all.onnx → enc_hybrid2_sym.onnx）
"""
import onnx, json, collections
from onnx import helper, shape_inference

MODEL = r'D:\desktop\加速推理框架\work_kernel\models\enc_hybrid2_all.onnx'
CLUSTERS = r'D:\desktop\加速推理框架\work_kernel\swoosh_full.json'
OUT = r'D:\desktop\加速推理框架\work_kernel\models\enc_hybrid2_sym.onnx'


def main():
    m = onnx.load(MODEL, load_external_data=False)
    g = m.graph
    # 原始具体形状判定空簇
    orig = onnx.load(r'D:\desktop\加速推理框架\models_1920_int8\sim\encoder.onnx', load_external_data=False)
    oi = shape_inference.infer_shapes(orig, strict_mode=False, data_prop=True)
    om = {v.name: v for v in oi.graph.value_info}
    def concrete(nm):
        v = om.get(nm)
        return bool(v and v.type.tensor_type.shape.dim and all(d.HasField('dim_value') for d in v.type.tensor_type.shape.dim))
    clusters = json.load(open(CLUSTERS, encoding='utf-8'))
    ffn = [c for c in clusters if c['n_nodes'] == 10]
    empty = [c for c in ffn if not concrete(c['ext_out'][1])]
    print(f'FFN {len(ffn)} 空簇 {len(empty)}')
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
            return  # 已有形状（具体或符号）不动
        elem = cur.type.tensor_type.elem_type if cur is not None else (
            onnx.TensorProto.UINT8 if nm.endswith('_quantized') else onnx.TensorProto.FLOAT)
        if rank3:
            shape = [f'{nm}#0', 1, f'{nm}#2']  # 秩 3，独立符号名，batch=1
        else:
            shape = []
        nv = helper.make_tensor_value_info(nm, elem, shape)
        if nm in g_vi:
            g.value_info.remove(g_vi[nm])
        g.value_info.append(nv)
        g_vi[nm] = nv
        fixed += 1
    for c in empty:
        names = set(c['ext_in']) | set(c['ext_out'])
        for n in c['nodes']:
            names.update(n['in']); names.update(n['out'])
        qc = c['ext_in'][1]
        cast_n = prod.get(qc)
        if cast_n is not None and cast_n.op_type == 'Cast':
            names.add(cast_n.input[0])  # in_proj MatMulInteger 输出 [T,1,C]
        wn = prod.get(c['ext_in'][2])
        if wn is not None:
            names.update(wn.input); names.update(wn.output)  # Where/Equal/z/l
        for cn in cons.get(c['ext_out'][1], []):
            if cn.op_type == 'DynamicQuantizeLinear':
                names.update(cn.input); names.update(cn.output)
        for nm in names:
            if nm.endswith('_scale') or nm.endswith('_zero_point'):
                set_sym(nm, rank3=False)
            else:
                set_sym(nm, rank3=True)
    print(f'补符号秩 value_info: {fixed}')
    onnx.checker.check_model(m)
    onnx.save(m, OUT)
    print('已保存', OUT)


if __name__ == '__main__':
    main()