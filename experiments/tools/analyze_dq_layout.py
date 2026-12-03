"""分析 enc_combo 的两块开销：(1) DynamicQuantizeLinear 的重复量化（同张量多次量化）
(2) 纯数据搬运链（Transpose/Slice/Concat/Reshape/Split）里可消除的 no-op 与可合并模式。
只读分析，不改模型。"""
import onnx, collections, sys

P = r"D:\desktop\加速推理框架\work_kernel\models\enc_combo.onnx"
m = onnx.load(P, load_external_data=False)
g = m.graph

producers = {}
for n in g.node:
    for o in n.output:
        producers[o] = n
consumers = collections.defaultdict(list)
for n in g.node:
    for i in n.input:
        consumers[i].append(n)

# ---------- (1) DQ 重复 ----------
dq = [n for n in g.node if n.op_type == "DynamicQuantizeLinear"]
byname = collections.Counter()
for n in dq:
    byname[n.input[0]] += 1
dup = {k: v for k, v in byname.items() if v > 1}
print("DynamicQuantizeLinear 节点数:", len(dq), " 唯一输入张量:", len(byname))
print("重复量化的张量数:", len(dup), " 重复次数总和:", sum(dup.values()))
for k, v in sorted(dup.items(), key=lambda x: -x[1])[:12]:
    prod = producers.get(k)
    kind = prod.op_type if prod is not None else "graph_input"
    print("   %-60s x%d  (producer=%s, fanout=%d)" % (k, v, kind, len(consumers[k])))
# 有多少 MatMulInteger 吃的是 DQ 输出
mmi = [n for n in g.node if n.op_type == "MatMulInteger"]
dq_out = set()
for n in dq:
    dq_out.add(n.output[0])
shared = [n for n in mmi if n.input[0] in dq_out]
print("MatMulInteger 数:", len(mmi), " 其 A 来自 DQ 的:", len(shared))

# 关注：DQ 输入是否来自 Slice（per-head）
dur = collections.Counter()
for n in dq:
    p = producers.get(n.input[0])
    dur[p.op_type if p is not None else "input"] += 1
print("DQ 输入的 producer 分布:", dict(dur))

# ---------- (2) 布局 no-op 检测 ----------
def const_shape(name):
    for init in g.initializer:
        if init.name == name:
            import numpy as np
            from onnx import numpy_helper
            return list(numpy_helper.to_array(init)) if len(init.dims) == 1 else None
    return None

noop = collections.Counter()
examples = []
for n in g.node:
    if n.op_type == "Concat" and len(n.input) == 1:
        noop["Concat(单输入)"] += 1
    if n.op_type == "Transpose":
        perm = None
        for a in n.attribute:
            if a.name == "perm":
                perm = list(a.ints)
        if perm and perm == list(range(len(perm))):
            noop["Transpose(恒等perm)"] += 1
    if n.op_type == "Reshape":
        tgt = producers.get(n.input[1]) if len(n.input) > 1 else None
        if tgt is not None and tgt.op_type == "Constant":
            noop["Reshape(常量shape)"] += 1
    if n.op_type == "Slice":
        # Slice 的起点/终点是否覆盖整维（近似：看常量参数）
        noop["Slice(总数)"] += 1
    if n.op_type == "Split":
        sp = [a for a in n.attribute if a.name == "num_outputs"]
        if sp and sp[0].i == 1:
            noop["Split(单输出)"] += 1
print("布局 no-op 检测:", dict(noop))

# 布局链长度：从某张量出发连续经过纯布局算子
LAYOUT = {"Transpose", "Slice", "Concat", "Reshape", "Split", "Unsqueeze", "Squeeze", "Gather", "Cast", "Shape"}
chains = 0
longest = 0
for n in g.node:
    if n.op_type in LAYOUT:
        # 沿单个消费者向下走
        steps = 0
        cur = n
        while steps < 20:
            nxt = None
            if len(cur.output) == 1:
                cs = consumers[cur.output[0]]
                if len(cs) == 1 and cs[0].op_type in LAYOUT:
                    nxt = cs[0]
            if nxt is None:
                break
            cur = nxt
            steps += 1
        if steps >= 2:
            chains += 1
            longest = max(longest, steps)
print("布局链（>=3 个连续布局算子）计数:", chains, " 最长链:", longest)
