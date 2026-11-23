#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对 ORT Exp/Log 真值逐位拟合 MLAS 可移植算法。
读取 probe_xs.bin / ort_yexp.bin / ort_ylog.bin，尝试多种归约/多项式/FMA 变体，
报告每种变体与 ORT 的逐位一致率，找出 bit-exact 算法。
"""
import numpy as np

D = r"C:\xasr-target\calib\out\fused"
xs = np.fromfile(r"D:\desktop\加速推理框架\work_kernel\models\probe_xs.bin", dtype="<f4")
yexp = np.fromfile(D + r"\ort_yexp.bin", dtype="<f4")
ylog = np.fromfile(D + r"\ort_ylog.bin", dtype="<f4")
N = xs.size
print("N=", N)

f32 = np.float32
f64 = np.float64
LOG2E = f32(1.4426950408889634)
LN2 = f32(0.6931471805599453)
LN2_HI = f32(0.693145751953125)
LN2_LO = f32(1.4286068203094172e-6)


def fma(a, b, c):
    # 正确舍入 FMA：double 中间再 round 到 f32
    return f32(f64(a) * f64(b) + f64(c))


def horner(r, coeffs, use_fma):
    p = f32(coeffs[-1])
    for c in coeffs[-2::-1]:
        p = fma(p, r, f32(c)) if use_fma else f32(f32(p * r) + f32(c))
    return p


def bitmatch(a, b):
    return int(np.sum(a.view(np.uint32) == b.view(np.uint32)))


def scale2n(p, n):
    # p * 2^n via exponent add (整数位加)，与 NEON 一致；p=exp(r)∈[0.707,1.414] 恒正规
    bits = p.view(np.uint32).astype(np.int64) + (n.astype(np.int64) << 23)
    return bits.astype("<u4").view("<f4")


# ---- EXP 候选 ----
def exp_candidate(xs, split, coeffs, use_fma, round_mode):
    x = xs.astype(f32)
    if round_mode == "rint":
        n = np.rint(f64(x) * f64(LOG2E)).astype(f32)
    else:
        n = f32(f64(x) * f64(LOG2E))
        n = np.floor(f64(n) + 0.5).astype(f32)
    if split == "single":
        r = f32(x - f32(n * LN2))
    else:
        r = f32(f32(x - f32(n * LN2_HI)) - f32(n * LN2_LO))
    p = horner(r, coeffs, use_fma)
    return scale2n(p, n.astype(np.int32))


# Taylor exp 系数 1/k!
tay = [1.0, 1.0, 0.5, 1.0/6, 1.0/24, 1.0/120, 1.0/720, 1.0/5040]
best = (0, None)
for split in ["single", "cody"]:
    for deg in [6, 7, 8]:
        for use_fma in [True, False]:
            for rm in ["rint", "floor"]:
                coeffs = tay[:deg+1]
                yh = exp_candidate(xs, split, coeffs, use_fma, rm)
                m = bitmatch(yh, yexp)
                if m > best[0]:
                    best = (m, (split, deg, use_fma, rm))
print("EXP best bitmatch=%d/%d (%.3f%%) cfg=%s" % (best[0], N, best[0]/N*100, best[1]))

# 也试 libm 对照
ml = np.exp(xs.astype(f64)).astype(f32)
print("EXP np.exp(f64->f32) bitmatch=%d/%d" % (bitmatch(ml, yexp), N))

# ---- 反推 MLAS 多项式目标值并拟合 minimax 系数 ----
x = xs.astype(f32)
n = np.rint(f64(x) * f64(LOG2E)).astype(f32)
r = f32(f32(x - f32(n * LN2_HI)) - f32(n * LN2_LO))
poly_target = scale2n(yexp, -n.astype(np.int32))  # MLAS poly(r) 的精确 fp32 值
rd = r.astype(f64)
# 有效样本：r 在归约区间内
mask = np.abs(rd) <= 0.35
print("reduced samples:", int(mask.sum()), "r range", rd[mask].min(), rd[mask].max())

for deg in [5, 6, 7, 8, 9]:
    # double LS 拟合 horner(r,c) ≈ poly_target
    A = np.vander(rd[mask], deg + 1, increasing=True)  # 列 1,r,r^2,...
    tgt = poly_target[mask].astype(f64)
    c, *_ = np.linalg.lstsq(A, tgt, rcond=None)
    cf = c.astype(f32)
    yh = horner(r, list(cf), True)
    yh = scale2n(yh, n.astype(np.int32))
    m = bitmatch(yh, yexp)
    print("EXP fit deg=%d bitmatch=%d/%d (%.3f%%) coeffs=%s" % (
        deg, m, N, m/N*100, [float(v) for v in cf]))


def ulp_add(a, d):
    b = a.view(np.int32).astype(np.int64) + d
    return b.astype("<i4").view("<f4")


def eval_exp(cf):
    yh = scale2n(horner(r, list(cf), True), n.astype(np.int32))
    return bitmatch(yh, yexp)


def refine(cf0, rounds=6, span=4):
    cf = cf0.copy()
    cur = eval_exp(cf)
    for _ in range(rounds):
        improved = False
        for i in range(len(cf)):
            best_d, best_m = 0, cur
            for d in range(-span, span + 1):
                if d == 0:
                    continue
                trial = cf.copy()
                trial[i] = ulp_add(trial[i:i+1], d)[0]
                m = eval_exp(trial)
                if m > best_m:
                    best_m, best_d = m, d
            if best_d != 0:
                cf[i] = ulp_add(cf[i:i+1], best_d)[0]
                cur = best_m
                improved = True
        if not improved:
            break
    return cf, cur


# 从 deg6 / deg8 LS 起点精修
for deg in [6, 8]:
    A = np.vander(rd[mask], deg + 1, increasing=True)
    c, *_ = np.linalg.lstsq(A, poly_target[mask].astype(f64), rcond=None)
    cf, m = refine(c.astype(f32))
    print("EXP refined deg=%d bitmatch=%d/%d (%.4f%%)" % (deg, m, N, m/N*100))
    print("   coeffs=", [float(v) for v in cf])
    print("   bits=", [hex(int(v.view(np.uint32))) for v in cf])

# ---- 诊断归约：反推 r_mlas 并对比 single/cody ----
cf6 = np.array([1.0, 1.0, 0.49999985098838806, 0.16666465997695923,
                0.04166938737034798, 0.008373713120818138, 0.0013789929216727614], dtype=f32)
r_single = f32(x - f32(n * LN2))
r_inv = np.log(poly_target.astype(f64))  # MLAS 实际归约 r 的近似
print("r_cody vs r_inv max diff:", float(np.max(np.abs(r.astype(f64) - r_inv))))
print("r_single vs r_inv max diff:", float(np.max(np.abs(r_single.astype(f64) - r_inv))))


def eval_exp_r(cf, rr):
    return bitmatch(scale2n(horner(rr, list(cf), True), n.astype(np.int32)), yexp)


print("deg6 cody  bitmatch=", eval_exp_r(cf6, r))
print("deg6 single bitmatch=", eval_exp_r(cf6, r_single))
# single 归约下重新 LS+精修
A = np.vander(r_single.astype(f64)[mask], 7, increasing=True)
c, *_ = np.linalg.lstsq(A, poly_target[mask].astype(f64), rcond=None)


def refine_single(cf0, rounds=6, span=4):
    cf = cf0.copy()
    cur = eval_exp_r(cf, r_single)
    for _ in range(rounds):
        imp = False
        for i in range(len(cf)):
            bd, bm = 0, cur
            for d in range(-span, span + 1):
                if d == 0:
                    continue
                t = cf.copy()
                t[i] = ulp_add(t[i:i+1], d)[0]
                m = eval_exp_r(t, r_single)
                if m > bm:
                    bm, bd = m, d
            if bd:
                cf[i] = ulp_add(cf[i:i+1], bd)[0]
                cur = bm
                imp = True
        if not imp:
            break
    return cf, cur


cfs, ms = refine_single(c.astype(f32))
print("EXP single refined bitmatch=%d/%d (%.4f%%)" % (ms, N, ms/N*100))
print("   coeffs=", [float(v) for v in cfs])

# ---- FMA Cody-Waite 归约（MLAS NEON  likely vfma）----
def r_fma_cody(round_mode):
    if round_mode == "rint":
        nn = np.rint(f64(x) * f64(LOG2E)).astype(f32)
    else:
        nn = np.floor(f64(f32(f64(x) * f64(LOG2E))) + 0.5).astype(f32)
    r1 = fma(-nn, LN2_HI, x)
    rr = fma(-nn, LN2_LO, r1)
    return nn, rr


for rm in ["rint", "floor"]:
    nn, rr = r_fma_cody(rm)
    # 用 deg6 cody 系数直接测
    m0 = bitmatch(scale2n(horner(rr, list(cf6), True), nn.astype(np.int32)), yexp)
    # 重新 LS + 精修
    mk = np.abs(rr.astype(f64)) <= 0.35
    A = np.vander(rr.astype(f64)[mk], 7, increasing=True)
    c, *_ = np.linalg.lstsq(A, poly_target[mk].astype(f64), rcond=None)
    cf = c.astype(f32)
    cur = bitmatch(scale2n(horner(rr, list(cf), True), nn.astype(np.int32)), yexp)
    for _ in range(8):
        imp = False
        for i in range(len(cf)):
            bd, bm = 0, cur
            for d in range(-5, 6):
                if d == 0:
                    continue
                t = cf.copy()
                t[i] = ulp_add(t[i:i+1], d)[0]
                mm = bitmatch(scale2n(horner(rr, list(t), True), nn.astype(np.int32)), yexp)
                if mm > bm:
                    bm, bd = mm, d
            if bd:
                cf[i] = ulp_add(cf[i:i+1], bd)[0]
                cur = bm
                imp = True
        if not imp:
            break
    print("EXP FMA-cody rm=%s: cf6_direct=%d refined=%d/%d (%.4f%%)" % (rm, m0, cur, N, cur/N*100))
    print("   coeffs=", [float(v) for v in cf])
    print("   bits=", [hex(int(v.view(np.uint32))) for v in cf])

# ================= LOG 拟合（double 拟合干净系数 + fp32 求值）=================
lx = f32(np.abs(xs.astype(f64)) + 1e-4).astype(f32)
ld = lx.astype(f64)
e = np.rint(np.log2(ld)).astype(np.int32)
md = ld * np.power(2.0, -e.astype(f64))          # double m ∈[√0.5,√2)
sd_d = (md - 1.0) / (md + 1.0)                    # double s
maskL = np.abs(sd_d) > 1e-5
s2d = sd_d * sd_d
# 真值 P_target = log(m)/(2s) （double，干净）
P_td = np.log(md[maskL]) / (2.0 * sd_d[maskL])
# fp32 求值用的 s（指数提取 m + fp32 除法）
ebits = (e.astype(np.int64) << 23)
m_f = (lx.view(np.uint32).astype(np.int64) - ebits).astype("<u4").view("<f4")
# 若 m 不在 [√0.5,√2) 需 ±1 修正；rint(log2) 已保证近似
s_f = f32(f32(m_f - f32(1.0)) / f32(m_f + f32(1.0)))
s2_f = f32(s_f * s_f)
eLN2 = f32(e.astype(f32) * LN2)
two_s = f32(f32(2.0) * s_f)
print("LOG s range:", sd_d[maskL].min(), sd_d[maskL].max())
for deg in [3, 4, 5]:
    A = np.vander(s2d[maskL], deg + 1, increasing=True)
    c, *_ = np.linalg.lstsq(A, P_td, rcond=None)
    cf = c.astype(f32)
    P = horner(s2_f, list(cf), True)
    yh = f32(eLN2 + f32(two_s * P))
    mm = bitmatch(yh, ylog)
    print("LOG dfit deg=%d bitmatch=%d/%d (%.3f%%) c=%s" % (deg, mm, N, mm/N*100, [float(v) for v in cf]))