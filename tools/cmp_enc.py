import numpy as np

d = r"C:\xasr-target\calib\out\fused"
b = np.fromfile(d + r"\e_b.bin", dtype=np.float32)
a = np.fromfile(d + r"\e_a.bin", dtype=np.float32)
print("n", b.size, "a", a.size)

eq = (b.view(np.uint32) == a.view(np.uint32))
print(f"bit_exact {eq.sum()}/{eq.size} ({eq.mean()*100:.4f}%)")
diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
print("max_abs", diff.max(), "mean_abs", diff.mean(), "max_rel", (diff / (np.abs(b).astype(np.float64) + 1e-9)).max())

# 每帧(205)聚合最大差
if b.size % 205 == 0:
    per = diff.reshape(205, -1).max(axis=1)
    top = np.argsort(per)[-5:][::-1]
    print("worst frames:", [(int(i), float(per[i])) for i in top])
    print("cols per frame", b.size // 205)
