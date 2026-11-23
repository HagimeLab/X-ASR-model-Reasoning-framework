import numpy as np
f32 = np.float32

xs = np.fromfile(r"C:\xasr-target\calib\out\fused\probe_xs.bin", dtype=np.float32)
truth = np.fromfile(r"C:\xasr-target\calib\out\fused\ort_ylog.bin", dtype=np.float32)
lx = (np.abs(xs).astype(np.float32) + f32(1e-4)).astype(np.float32)

alpha = [f32(v) for v in [0.18256296349849254, 1.0000000190281063, 1.0000000190281136]]
beta = [f32(v) for v in [0.049616247954120038, 0.59923249590823520, 1.4999999999999927, 1.0]]
ln2 = f32(np.float64(0.69314718055994530941723212145818))

def bits(a): return np.asarray(a, dtype=np.float32).view(np.uint32)

b = bits(lx)
e = ((b >> 23) & 0xFF).astype(np.int32) - 126
ef = e.astype(np.float32)
m = ((b & np.uint32(0x007FFFFF)) | np.uint32(0x3F000000)).view(np.float32).astype(np.float32)
mask = m < f32(0.707106781186547524)
tmp = np.where(mask, m, f32(0.0)).astype(np.float32)
x = (m - f32(1.0)).astype(np.float32)
e = (ef - np.where(mask, f32(1.0), f32(0.0))).astype(np.float32)
x = (x + tmp).astype(np.float32)

def ppolevl(x, coef):
    r = np.full_like(x, coef[0])
    for c in coef[1:]:
        r = (r * x + np.float32(c)).astype(np.float32)
    return r

p = ppolevl(x, alpha)
p = (x * p).astype(np.float32)
q = ppolevl(x, beta)
r = (p / q).astype(np.float32)
res = np.float32(np.float64(e) * np.float64(ln2) + np.float64(r))  # final pmadd = FMA

eq = bits(res) == bits(truth)
u = np.abs(bits(res).astype(np.int64) - bits(truth).astype(np.int64))
print(f"rational-plog bit_exact={eq.sum()}/{eq.size} ({eq.mean()*100:.4f}%) max_ulp={int(u.max())}")
idx = np.where(~eq)[0][:4]
for i in idx:
    print(f"x={lx[i]:.7g} truth={truth[i]:.9e}({bits(truth)[i]:08x}) mine={res[i]:.9e}({bits(res)[i]:08x})")
