#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按 Eigen 3.4.0 plog_impl_float 源码逐指令复现（NEON pmadd=FMA 单次舍入），
对真值 ort_ylog.bin 验证逐位。输入 lx=Abs(probe_xs)+1e-4。"""
import numpy as np

M = r"D:\desktop\加速推理框架\work_kernel\models"
D = r"C:\xasr-target\calib\out\fused"
xs = np.load(M + r"\probe_xs.npy")
yl = np.fromfile(D + r"\ort_ylog.bin", dtype=np.float32)
lx = (np.abs(xs) + np.float32(1e-4)).astype(np.float32)

f32 = np.float32
f64 = np.float64

def fma(a, b, c):  # a*b+c 单次舍入
    return (a.astype(f64) * b.astype(f64) + c.astype(f64)).astype(f32)
def mul(a, b):
    return (a * b).astype(f32)
def add(a, b):
    return (a + b).astype(f32)
def sub(a, b):
    return (a - b).astype(f32)

P0=f32(7.0376836292E-2); P1=f32(-1.1514610310E-1); P2=f32(1.1676998740E-1)
P3=f32(-1.2420140846E-1); P4=f32(1.4249322787E-1); P5=f32(-1.6668057665E-1)
P6=f32(2.0000714765E-1); P7=f32(-2.4999993993E-1); P8=f32(3.3333331174E-1)
SQRTHF=f32(0.707106781186547524)
NEG_HALF=f32(-0.5)
ONE=f32(1.0)
MIN_NORM=f32(1.17549435e-38)
LN2=f32(0.69314718055994530941723212145818)


def plog_impl_float(_x):
    x = np.maximum(_x.astype(f32), MIN_NORM)
    m, e = np.frexp(x.astype(f64))
    m = m.astype(f32)
    e = e.astype(f32)
    mask = m < SQRTHF
    tmp = np.where(mask, m, f32(0.0))
    x = sub(m, ONE)
    e = sub(e, np.where(mask, ONE, f32(0.0)))
    x = add(x, tmp)
    x2 = mul(x, x)
    x3 = mul(x2, x)
    y  = fma(P0, x, P1)
    y1 = fma(P3, x, P4)
    y2 = fma(P6, x, P7)
    y  = fma(y, x, P2)
    y1 = fma(y1, x, P5)
    y2 = fma(y2, x, P8)
    y  = fma(y, x3, y1)
    y  = fma(y, x3, y2)
    y  = mul(y, x3)
    y  = fma(NEG_HALF, x2, y)
    x  = add(x, y)
    x  = fma(e, LN2, x)
    return x


got = plog_impl_float(lx)
eq = got.view(np.uint32) == yl.view(np.uint32)
print(f"Eigen3.4 plog bit-exact = {eq.mean()*100:.4f}%   mismatches={int((~eq).sum())}/{eq.size}")
if not eq.all():
    idx = np.where(~eq)[0][:8]
    for i in idx:
        print(f"  x={lx[i]!r} got={got[i]!r} want={yl[i]!r} ulp_delta={int(got.view(np.int32)[i]-yl.view(np.int32)[i])}")