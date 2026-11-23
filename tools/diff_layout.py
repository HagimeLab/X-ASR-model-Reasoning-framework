import numpy as np

d = r"C:\xasr-target\calib\out\fused"
b = np.fromfile(d + r"\e_b.bin", dtype=np.float32)
f = np.fromfile(d + r"\e_f.bin", dtype=np.float32)   # conv-only (SwooshR) 漂移
l = np.fromfile(d + r"\e_l.bin", dtype=np.float32)   # lfull，已知 100% 逐位

neq = (b.view(np.uint32) != f.view(np.uint32))
idx = np.where(neq)[0]
print("total", b.size, "diff", idx.size, f"({idx.size/b.size*100:.2f}%)")
print("first 10 diff idx", idx[:10].tolist())
print("last 10 diff idx", idx[-10:].tolist())

# 差分在连续段上的分布：按 1024 分块统计
nb = 786435 // 1024 + 1
per = np.zeros(nb)
np.add.at(per, (idx // 1024), 1)
top = np.argsort(per)[-6:][::-1]
print("worst 1K-blocks (block, count):", [(int(t), int(per[t])) for t in top])
print("mean count per block", per.mean())

# 是否只落在张量末尾？最后 5% 区域
tail_start = int(b.size * 0.95)
print("diff in last 5%:", int((idx >= tail_start).sum()))

# 逐帧? 尝试 1536 帧 × 512 通道 (786432)，剩下 3
for shape in [(1536, 512), (512, 1536), (205, 3836), (3836, 205)]:
    if shape[0] * shape[1] <= b.size:
        r = neq[: shape[0] * shape[1]].reshape(shape)
        row_bad = r.sum(axis=1)
        col_bad = r.sum(axis=0)
        print(f"shape {shape}: rows with diff {int((row_bad>0).sum())}/{shape[0]}, cols with diff {int((col_bad>0).sum())}/{shape[1]}")
        break
