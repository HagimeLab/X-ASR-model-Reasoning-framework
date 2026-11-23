"""元素级链统计：Mul/Add/Sub 的连续链（每元素独立、无归约）→ 融合后天然逐位。
同时统计 DQ 前驱链，判断"融合 elementwise + DQ"的可行规模。"""
import onnx, collections

P = r"D:\desktop\加速推理框架\work_kernel\models\enc_combo.onnx"
g = onnx.load(P, load_external_data=False).graph
prod = {o: n for n in g.node for o in n.output}
cons = collections.defaultdict(list)
for n in g.node:
    for i in n.input:
        cons[i].append(n)

EW = {"Mul", "Add", "Sub", "Div", "Neg", "Abs", "Sqrt", "Erf", "Tanh", "Sigmoid", "Exp", "Log", "Pow", "Relu", "Where", "Equal", "Cast"}
PURE = {"Mul", "Add", "Sub"}  # 每元素独立，融合最安全

# 1) 纯 elementwise 链（只沿单消费者、且输入不含常量广播外的分支）
chains = []
for n in g.node:
    if n.op_type not in PURE:
        continue
    seq = [n]
    cur = n
    while True:
        if len(cur.output) != 1:
            break
        us = cons[cur.output[0]]
        if len(us) != 1 or us[0].op_type not in PURE:
            break
        cur = us[0]
        seq.append(cur)
        if len(seq) > 8:
            break
    if len(seq) >= 2:
        chains.append(seq)

print("纯 Mul/Add/Sub 连续链数：", len(chains))
lens = collections.Counter(len(c) for c in chains)
print("链长分布：", dict(sorted(lens.items())))
nodes_cov = sum(len(c) for c in chains)
print("被覆盖的纯 elementwise 节点数：", nodes_cov, "/ 总", sum(1 for n in g.node if n.op_type in PURE))
saved = sum(len(c) - 1 for c in chains)
print("融合后可省下的中间张量写回次数（≈省下的算子数）：", saved)

# 2) elementwise -> DQ 直接相邻
n_dq_after_ew = 0
for n in g.node:
    if n.op_type != "DynamicQuantizeLinear":
        continue
    p = prod.get(n.input[0])
    if p is not None and p.op_type in PURE:
        n_dq_after_ew += 1
print("DQ 紧跟在纯 elementwise 之后的数量：", n_dq_after_ew, "/ 308")

# 3) 每个 DQ 输入张量的 fanout（是否还有别的消费者）
for kind in ("Add", "Mul", "Sub"):
    cnt = 0
    for n in g.node:
        if n.op_type != "DynamicQuantizeLinear":
            continue
        p = prod.get(n.input[0])
        if p is not None and p.op_type == kind:
            if len(cons[n.input[0]]) == 1:
                cnt += 1
    print("DQ 输入来自 %s 且该张量只有一个消费者：%d" % (kind, cnt))
