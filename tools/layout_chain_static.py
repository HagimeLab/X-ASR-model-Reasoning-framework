"""统计布局链的形状静态性：决定能否用"离线编译索引 + 单趟拷贝"融合。
对每个布局算子记录其输入/输出是否有完整静态形状（无符号维）。"""
import onnx, collections

P = r"D:\desktop\加速推理框架\work_kernel\models\enc_combo.onnx"
m = onnx.load(P, load_external_data=False)
m = onnx.shape_inference.infer_shapes(m, strict_mode=False, data_prop=True)
g = m.graph

shapes = {}
static = {}
for vi in list(g.value_info) + list(g.input) + list(g.output):
    t = vi.type.tensor_type
    if not t.HasField("shape"):
        continue
    dims = []
    ok = True
    for d in t.shape.dim:
        if d.HasField("dim_value") and d.dim_value > 0:
            dims.append(d.dim_value)
        else:
            ok = False
            dims.append(None)
    shapes[vi.name] = dims
    static[vi.name] = ok

LAYOUT = {"Transpose", "Slice", "Concat", "Reshape", "Split", "Unsqueeze", "Squeeze", "Gather", "Shape", "Expand"}
cons = collections.defaultdict(list)
for n in g.node:
    for i in n.input:
        cons[i].append(n)

chains = []
for n in g.node:
    if n.op_type not in LAYOUT:
        continue
    seq = [n]
    cur = n
    while True:
        if len(cur.output) != 1:
            break
        us = cons[cur.output[0]]
        if len(us) != 1 or us[0].op_type not in LAYOUT:
            break
        cur = us[0]
        seq.append(cur)
        if len(seq) > 10:
            break
    if len(seq) >= 3:
        chains.append(seq)

print("3 个以上连续布局算子的链:", len(chains))
allstatic = 0
partial = 0
nodes_in_chains = 0
kinds = collections.Counter()
for seq in chains:
    nodes_in_chains += len(seq)
    ok = True
    sig = []
    for n in seq:
        s = static.get(n.input[0], False)
        if not s:
            ok = False
        sig.append(n.op_type)
    kinds[" > ".join(sig)] += 1
    if ok:
        allstatic += 1
    elif any(static.get(n.input[0], False) for n in seq):
        partial += 1
print("其中链上所有张量形状全静态:", allstatic, " 部分静态:", partial, " 全动态:", len(chains) - allstatic - partial)
print("这些链覆盖的布局算子数:", nodes_in_chains, "(占布局算子总数比例待算)")
print("\n最常见的链型（前 10）：")
for k, v in kinds.most_common(10):
    print("  %-60s x%d" % (k[:60], v))
