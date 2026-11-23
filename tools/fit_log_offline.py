#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""离线逆向识别 ORT Log(float32) 算法：以 FMA 语义复现 cephes/Eigen plog 候选，
对真值 ort_ylog.bin 统计逐位率。输入 lx=Abs(probe_xs)+1e-4（gen_exp_log_probe.py 确认）。
FMA(a,b,c)=round_f32(a*b+c)（float64 中间精确）。非融合 mul/add 各自 round_f32。
"""
import numpy as np

M = r"D:\desktop\加速推理框架\work_kernel\models"
D = r"C:\xasr-target\calib\out\fused"
xs = np.load(M + r"\probe_xs.npy")
yl = np.fromfile(D + r"\ort_ylog.bin", dtype=np.float32)
lx = (np.abs(xs) + np.float32(1e-4)).astype(np.float32)

f32 = np.float32
f64 = np.float64


def fma(a, b, c):
    return (a.astype(f64) * b.astype(f64) + c.astype(f64)).astype(f32)


def mul(a, b):
    return (a * b).astype(f32)


def add(a, b):
    return (a + b).astype(f32)


P = [7.0376836292e-2, -1.1514610310e-1, 1.1676998740e-1, -1.2420140846e-1,
     1.4249322787e-1, -1.6668057665e-1, 2.0000714765e-1, -2.4999993993e-1,
     3.3333331174e-1]
P = [f32(v) for v in P]
Q1 = f32(-2.12194440e-4)
Q2 = f32(0.693359375)
SQRT05 = f32(0.707106781186547524)


def frexp_eigen(x):
    # mantissa in [0.5,1), exponent ei ; subnormal flush via *2^23
    ei = np.zeros_like(x)
    mask = x < f32(1.17549435e-38)
    x = np.where(mask, mul(x, f32(8388608.0)), x)
    ei = np.where(mask, add(ei, f32(-23.0)), ei)
    m, e = np.frexp(x.astype(f64))
    m = m.astype(f32)
    ei = add(ei, e.astype(f32))
    return m, ei


def cephes_log(x, horner_fma=True, tail="fma"):
    m, ei = frexp_eigen(x)
    lt = m < SQRT05
    m = np.where(lt, add(m, m), m)
    ei = np.where(lt, add(ei, f32(-1.0)), ei)
    t = add(m, f32(-1.0))
    z = mul(t, t)
    if horner_fma:
        y = P[0]
        for c in P[1:]:
            y = fma(y, t, c)
    else:
        y = P[0]
        for c in P[1:]:
            y = add(mul(y, t), c)
    y = mul(y, t)
    y = mul(y, z)
    if tail == "fma":
        y = fma(ei, Q1, y)
        y = fma(f32(-0.5), z, y)
        y = add(y, t)
        y = fma(ei, Q2, y)
    elif tail == "sep":
        y = add(y, mul(ei, Q1))
        y = add(y, mul(f32(-0.5), z))
        y = add(y, t)
        y = add(y, mul(ei, Q2))
    elif tail == "q_first":
        y = add(y, t)
        y = fma(f32(-0.5), z, y)
        y = fma(ei, Q1, y)
        y = fma(ei, Q2, y)
    return y


def report(name, y):
    eq = (y.view(np.uint32) == yl.view(np.uint32))
    print(f"{name}: bitexact={eq.mean()*100:.3f}%  maxulp_diff={np.max(np.abs(y.astype(f64)-yl.astype(f64))):.3e}")


for hf in (True, False):
    for tail in ("fma", "sep", "q_first"):
        report(f"cephes horner_fma={hf} tail={tail}", cephes_log(lx, hf, tail))