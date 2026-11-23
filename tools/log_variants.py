import numpy as np

f32 = np.float32
xs = np.fromfile(r"C:\xasr-target\calib\out\fused\probe_xs.bin", dtype=np.float32)
truth = np.fromfile(r"C:\xasr-target\calib\out\fused\ort_ylog.bin", dtype=np.float32)
lx = (np.abs(xs).astype(np.float32) + f32(1e-4)).astype(np.float32)

P = [f32(v) for v in [7.0376836292E-2, -1.1514610310E-1, 1.1676998740E-1, -1.2420140846E-1,
                      1.4249322787E-1, -1.6668057665E-1, 2.0000714765E-1, -2.4999993993E-1, 3.3333331174E-1]]

def bits(a):
    return np.asarray(a, dtype=np.float32).view(np.uint32)

def emul(use_fma):
    x = np.maximum(lx, f32(2.0**-126)).astype(np.float32)
    b = bits(x)
    e = ((b >> 23) & 0xFF).astype(np.int32) - 126
    ef = e.astype(np.float32)
    m = ((b & np.uint32(0x007FFFFF)) | np.uint32(0x3F000000)).view(np.float32).astype(np.float32)
    mask = m < f32(0.707106781186547524)
    tmp = np.where(mask, m, f32(0.0)).astype(np.float32)
    x0 = (m - f32(1.0)).astype(np.float32)
    ef = (ef - np.where(mask, f32(1.0), f32(0.0))).astype(np.float32)
    x0 = (x0 + tmp).astype(np.float32)

    def madd(a, b2, c):
        if use_fma:
            return np.float32(np.float64(a) * np.float64(b2) + np.float64(c))
        return (np.float32(a) * np.float32(b2) + np.float32(c)).astype(np.float32)

    x2 = (x0 * x0).astype(np.float32)
    x3 = (x2 * x0).astype(np.float32)
    y = madd(P[0], x0, P[1]); y1 = madd(P[3], x0, P[4]); y2 = madd(P[6], x0, P[7])
    y = madd(y, x0, P[2]); y1 = madd(y1, x0, P[5]); y2 = madd(y2, x0, P[8])
    y = madd(y, x3, y1); y = madd(y, x3, y2)
    y = (y * x3).astype(np.float32)
    y = madd(f32(-0.5), x2, y)
    x0 = (x0 + y).astype(np.float32)
    return madd(ef, f32(0.6931471805599453), x0)

for name, f in [("FMA", True), ("noFMA", False)]:
    r = emul(f)
    eq = bits(r) == bits(truth)
    u = np.abs(bits(r).astype(np.int64) - bits(truth).astype(np.int64))
    print(f"{name:6s} bit_exact={eq.sum()}/{eq.size} ({eq.mean()*100:.4f}%) max_ulp={int(u.max())}")
