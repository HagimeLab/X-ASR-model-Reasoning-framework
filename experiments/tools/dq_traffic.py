"""给 DQ 的输入张量估算体量：判断"融合 elementwise+SwooshLFull → DQ"值不值得。
用 onnx.shape_inference 拿到形状（符号维按 T=1536 帧、H=512 处理），统计每次 run 需要
被 DQ 读几遍、共多少 MB 流量。"""
import onnx, collections, numpy as np

P = r"D:\desktop\加速推理框架\work_kernel\models\enc_combo.onnx"
m = onnx.load(P, load_external_data=False)
try:
    m = onnx.shape_inference.infer_shapes(m, strict_mode=False, data_prop=True)
except Exception as e:
    print("shape_inference 失败:", e)
g = m.graph

shapes = {}
for vi in list(g.value_info) + list(g.input) + list(g.output):
    t = vi.type.tensor_type
    if not t.HasField("shape"):
        continue
    dims = []
    for d in t.shape.dim:
        if d.HasField("dim_value"):
            dims.append(d.dim_value)
        else:
            dims.append(None)
    shapes[vi.name] = dims

prod = {o: n for n in g.node for o in n.output}

dq = [n for n in g.node if n.op_type == "DynamicQuantizeLinear"]
by_kind = collections.Counter()
bytes_by_kind = collections.Counter()
unknown = 0
for n in dq:
    p = prod.get(n.input[0])
    kind = p.op_type if p is not None else "input"
    sh = shapes.get(n.input[0])
    if sh is None:
        unknown += 1
        by_kind[kind + "(?shape)"] += 1
        continue
    n_elem = 1
    for d in sh:
        n_elem *= (d if d is not None else 1)
    by_kind[kind] += 1
    bytes_by_kind[kind] += n_elem * 4

tot_bytes = sum(bytes_by_kind.values())
print("DQ 节点 %d，其中形状未知 %d" % (len(dq), unknown))
print("%-24s %6s %12s" % ("DQ输入producer", "count", "每次run f32 MB"))
for k, v in by_kind.most_common():
    mb = bytes_by_kind.get(k, 0) / 1e6
    print("%-24s %6d %12.1f" % (k, v, mb))
print("合计 DQ 前向输入流量 ≈ %.1f MB（一次图执行）" % (tot_bytes / 1e6))
print("若把 producer 与 DQ 融合，可省掉：写 f32 一遍 + 读 f32 两遍 → 约省 3 份 ≈ %.1f MB/次" % (3 * tot_bytes / 1e6))
