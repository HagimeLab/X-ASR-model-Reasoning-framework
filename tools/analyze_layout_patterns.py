"""细查布局链的可抵消模式（不改变数值，天然逐位）：
1) Reshape->Reshape 合并
2) Transpose->Transpose 复合为恒等 / 复合为单次
3) Slice->Concat 重建原张量（互补切片）
4) Unsqueeze->Squeeze、Reshape->Reshape 直接消掉
5) Reshape->Transpose->Reshape（可并为单次置换拷贝）
输出各类计数，供估收益。"""
import onnx, collections

P = r"D:\desktop\加速推理框架\work_kernel\models\enc_combo.onnx"
g = onnx.load(P, load_external_data=False).graph

prod = {o: n for n in g.node for o in n.output}
cons = collections.defaultdict(list)
for n in g.node:
    for i in n.input:
        cons[i].append(n)

def attr_perm(n):
    for a in n.attribute:
        if a.name == "perm":
            return list(a.ints)
    return None

def single_users(n):
    if len(n.output) != 1:
        return []
    return cons[n.output[0]]

stats = collections.Counter()
detail = []

# 1) Reshape -> Reshape
for n in g.node:
    if n.op_type != "Reshape":
        continue
    us = single_users(n)
    if len(us) == 1 and us[0].op_type == "Reshape":
        stats["Reshape->Reshape"] += 1

# 2) Transpose -> Transpose
for n in g.node:
    if n.op_type != "Transpose":
        continue
    p1 = attr_perm(n)
    us = single_users(n)
    if len(us) != 1 or us[0].op_type != "Transpose":
        continue
    p2 = attr_perm(us[0])
    if p1 is None or p2 is None:
        stats["Transpose->Transpose(无perm)"] += 1
        continue
    comp = [p1[i] for i in p2]
    if comp == list(range(len(p1))):
        stats["Transpose->Transpose(复合为恒等)"] += 1
        detail.append(("T*T=identity", n.name, us[0].name))
    else:
        stats["Transpose->Transpose(复合为单置换)"] += 1
        detail.append(("T*T=perm%s" % comp, n.name, us[0].name))

# 3) Slice -> Concat（互补切片重建）
concat_from_slices = 0
recon = 0
for n in g.node:
    if n.op_type != "Concat":
        continue
    srcs = [prod.get(i) for i in n.input]
    if all(s is not None and s.op_type == "Slice" for s in srcs):
        concat_from_slices += 1
        base = {s.input[0] for s in srcs}
        if len(base) == 1:
            recon += 1
stats["Concat(全部输入来自Slice)"] = concat_from_slices
stats["Concat(Slice同源重建)"] = recon

# 4) Unsqueeze -> Reshape / Squeeze 消掉
for n in g.node:
    if n.op_type == "Unsqueeze":
        us = single_users(n)
        if len(us) == 1 and us[0].op_type in ("Reshape", "Squeeze"):
            stats["Unsqueeze->%s" % us[0].op_type] += 1

# 5) Reshape -> Transpose -> Reshape
for n in g.node:
    if n.op_type != "Reshape":
        continue
    us = single_users(n)
    if len(us) != 1 or us[0].op_type != "Transpose":
        continue
    u2 = single_users(us[0])
    if len(u2) == 1 and u2[0].op_type == "Reshape":
        stats["Reshape->Transpose->Reshape"] += 1

print("布局模式统计：")
for k, v in stats.items():
    print("  %-34s %d" % (k, v))
print("\nTranspose 对示例（前 10）：")
for d in detail[:10]:
    print("  ", d)
