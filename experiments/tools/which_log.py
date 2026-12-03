import numpy as np, ctypes, struct

xs = np.fromfile(r"C:\xasr-target\calib\out\fused\probe_xs.bin", dtype=np.float32)
ylog = np.fromfile(r"C:\xasr-target\calib\out\fused\ort_ylog.bin", dtype=np.float32)
yexp = np.fromfile(r"C:\xasr-target\calib\out\fused\ort_yexp.bin", dtype=np.float32)
print("n xs", xs.size, "n ylog", ylog.size, "n yexp", yexp.size)

lx = (np.abs(xs).astype(np.float32) + np.float32(1e-4)).astype(np.float32)

def bits(a):
    return a.astype(np.float32).view(np.uint32)

# candidate 1: double log rounded to f32
c1 = np.float32(np.log(lx.astype(np.float64)))
# candidate 2: libm logf via ctypes (msvcrt)
lib = ctypes.CDLL("msvcrt.dll")
lib.logf.restype = ctypes.c_float
lib.logf.argtypes = [ctypes.c_float]
c2 = np.array([lib.logf(float(v)) for v in lx], dtype=np.float32)

def match(a):
    eq = (bits(a) == bits(ylog))
    ulp = np.abs(bits(a).astype(np.int64) - bits(ylog).astype(np.int64))
    return eq.sum(), eq.mean() * 100, int(ulp.max())

print("double-log->f32 :", match(c1))
print("libm logf      :", match(c2))

# show a few where double-log differs from truth
d = np.where(bits(c1) != bits(ylog))[0][:5]
for i in d:
    print(f"x={lx[i]:.7g} truth={ylog[i]:.9e}({bits(ylog)[i]:08x}) dlog={c1[i]:.9e}({bits(c1)[i]:08x})")
