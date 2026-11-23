"""精确统计可融合的元素级边（A->B 都是 Mul/Add/Sub，且 A 的输出只被 B 消费）。
每条这样的边融合后省一次 f32 中间张量的写+读。"""
import onnx, collections

P = r"D:\desktop\加速推理框架\work_kernel\models\enc_combo.onnx"
g = onnx.load(P, load_external_data=False).graph
cons = collections.defaultdict(list)
for n in g.node:
    for i in n.input:
        cons[i].append(n)
prod = {o: n for n in g.node for o in n.output}
PURE = {"Mul", "Add", "Sub"}

edges = 0
edges_by_kind = collections.Counter()
covered = set()
total_pure = sum(1 for n in g.node if n.op_type in PURE)
for n in g.node:
    if n.op_type not in PURE or len(n.output) != 1:
        continue
    us = cons[n.output[0]]
    if len(us) != 1 or us[0].op_type not in PURE:
        continue
    edges += 1
    edges_by_kind["%s->%s" % (n.op_type, us[0].op_type)] += 1
    covered.add(id(n))
    covered.add(id(us[0]))

print("纯 elementwise 节点总数:", total_pure)
print("可直接融合的相邻边:", edges)
print("覆盖的节点数:", len(covered), "(%.0f%%)" % (100 * len(covered) / total_pure))
print("边类型分布:")
for k, v in edges_by_kind.most_common(8):
    print("   %-14s %d" % (k, v))

# 每个 DQ 的输入张量别的消费者数量分布
others = collections.Counter()
for n in g.node:
    if n.op_type != "DynamicQuantizeLinear":
        continue
    p = prod.get(n.input[0])
    if p is not None and p.op_type in PURE:
        others[len(cons[n.input[0]])] += 1
print("DQ(elementwise 前驱) 输入张量的消费者数分布:", dict(others))
