import numpy as np
f32 = np.float32

xs = np.fromfile(r"C:\xasr-target\calib\out\fused\probe_xs.bin", dtype=np.float32)
truth = np.fromfile(r"C:\xasr-target\calib\out\fused\ort_ylog.bin", dtype=np.float32)
lx = (np.abs(xs).astype(np.float32) + f32(1e-4)).astype(np.float32)

alpha = [f32(v) for v in [0.18256296349849254, 1.0000000190281063, 1.0000000190281136]]
beta = [f32(v) for v in [0.049616247954120038, 0.59923249590823520, 1.4999999999999927, 1.0]]
ln2 = f32(np.float64(0.69314718055994530941723212145818))

def bits(a): return np.asarray(a, dtype=np.float32).view(np.uint32)
def madd(a, b2, c): return np.float32(np.float64(a) * np.float64(b2) + np.float64(c))

b = bits(lx)
e = (((b >> 23) & 0xFF).astype(np.int32) - 126).astype(np.float32)
m = ((b & np.uint32(0x007FFFFF)) | np.uint32(0x3F000000)).view(np.float32).astype(np.float32)
mask = m < f32(0.707106781186547524)
tmp = np.where(mask, m, f32(0.0)).astype(np.float32)
x0 = (m - f32(1.0)).astype(np.float32)
e = (e - np.where(mask, f32(1.0), f32(0.0))).astype(np.float32)
x0 = (x0 + tmp).astype(np.float32)

def ppolevl(x, coef, fma):
    r = np.full_like(x, coef[0])
    for c in np.float32(coef[1:]):
        r = madd(r, x, c) if fma else (r * x + c).astype(np.float32)
    return r.astype(np.float32)

def run(fma_poly, fma_final, fma_xp):
    p = ppolevl(x0, alpha, fma_poly)
    p = madd(x0, p, f32(0.0)) if fma_xp else (x0 * p).astype(np.float32)
    q = ppolevl(x0, beta, fma_poly)
    r = (p / q).astype(np.float32)
    return madd(e, ln2, r) if fma_final else (e * ln2 + r).astype(np.float32)

for fp in (False, True):
    for ff in (False, True):
        for fx in (False, True):
            res = run(fp, ff, fx)
            eq = bits(res) == bits(truth)
            u = np.abs(bits(res).astype(np.int64) - bits(truth).astype(np.int64))
            print(f"polyFMA={int(fp)} finalFMA={int(ff)} xpFMA={int(fx)}  exact={eq.sum()}/{eq.size} ({eq.mean()*100:.4f}%) maxulp={int(u.max())}")
