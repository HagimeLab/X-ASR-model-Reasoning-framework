#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cmp_fast_full.py — 快模型 vs 满模型 同音频输出直接对照（无需外部参考）。

两套模型跑同一段音频（xasr-cli track，与 App TrackBuilder 同路径），直接比对
它们的整轨输出差异。这是量化精度代价最干净的度量：
  · 输出逐字相同 → 准确率完全一致（差距 0）；
  · 输出有差异   → 差异率 = 编辑距离 / 字数，即两者准确率差距的上界。

归一化与 eval_track_cer.py 同口径（仅 CJK + 字母数字、转小写）。

用法：
  python tools/cmp_fast_full.py --root tests/cer_fastfull_20261120 \
      --a fast --b full --out tests/cer_fastfull_20261120/cmp.json
每个 BV 目录需含 <a>.json 与 <b>.json（[{s,e,t}]）。
"""
import argparse
import json
import os
import re


def norm(s):
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", s.lower())


def edist(a, b):
    """返回 (总编辑数, S, D, I)，D = a 有 b 无（a→b 删除）。标准 DP + 回溯。"""
    la, lb = len(a), len(b)
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        ai = a[i - 1]
        for j in range(1, lb + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1,
                           dp[i - 1][j - 1] + (ai != b[j - 1]))
    i, j = la, lb
    S = D = I = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] != b[j - 1]:
                S += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            D += 1
            i -= 1
        else:
            I += 1
            j -= 1
    return S + D + I, S, D, I


def joined(segs):
    segs = sorted(segs, key=lambda x: x["s"])
    return norm("".join(s["t"] for s in segs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--a", default="fast", help="模型 A 输出文件名（不含 .json）")
    ap.add_argument("--b", default="full", help="模型 B 输出文件名")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    results = []
    for bvid in sorted(os.listdir(args.root)):
        d = os.path.join(args.root, bvid)
        if not os.path.isdir(d):
            continue
        pa, pb = os.path.join(d, args.a + ".json"), os.path.join(d, args.b + ".json")
        if not (os.path.isfile(pa) and os.path.isfile(pb)):
            continue
        sa = json.load(open(pa, encoding="utf-8"))
        sb = json.load(open(pb, encoding="utf-8"))
        ta, tb = joined(sa), joined(sb)
        raw_same = open(pa, "rb").read() == open(pb, "rb").read()
        edits, S, D, I = edist(ta, tb)
        denom = max(len(ta), len(tb), 1)
        rate = edits / denom
        # 逐段差异（按时间重叠对齐）
        diffs = []
        for x in sa:
            best = None
            for y in sb:
                ov = min(x["e"], y["e"]) - max(x["s"], y["s"])
                if ov > 0 and (best is None or ov > best[0]):
                    best = (ov, y)
            if best:
                y = best[1]
                if norm(x["t"]) != norm(y["t"]):
                    diffs.append({"s": round(x["s"], 2),
                                  args.a: x["t"].strip(), args.b: y["t"].strip()})
        r = {"bvid": bvid, "segs_a": len(sa), "segs_b": len(sb),
             "chars_a": len(ta), "chars_b": len(tb),
             "raw_identical": raw_same, "norm_identical": ta == tb,
             "edits": edits, "S": S, "D": D, "I": I,
             "disagree_rate": round(rate, 5), "diff_segs": diffs}
        results.append(r)
        print(f"\n=== {bvid} ===")
        print(f"  段数 {args.a}={len(sa)} {args.b}={len(sb)} | 字数 {args.a}={len(ta)} {args.b}={len(tb)}")
        print(f"  原始逐字节相同: {raw_same} | 归一化相同: {ta == tb}")
        print(f"  编辑距离={edits} (S={S} D={D} I={I}) | 差异率={rate*100:.3f}%")
        if diffs:
            print(f"  差异段 {len(diffs)} 处（前 8）:")
            for x in diffs[:8]:
                print(f"    [{x['s']}s] {args.a}: {x[args.a]}")
                print(f"           {args.b}: {x[args.b]}")

    tot_a = sum(r["chars_a"] for r in results)
    tot_b = sum(r["chars_b"] for r in results)
    tot_e = sum(r["edits"] for r in results)
    micro = tot_e / max(tot_a, tot_b, 1)
    print("\n=== 汇总 ===")
    print(f"  视频数 {len(results)} | 总字数 {args.a}={tot_a} {args.b}={tot_b}")
    print(f"  总编辑距离 {tot_e} | 微平均差异率 {micro*100:.3f}%")
    print(f"  全部逐字相同: {all(r['norm_identical'] for r in results)}")
    if args.out:
        json.dump({"per_video": results, "micro_disagree_rate": micro,
                   "all_identical": all(r["norm_identical"] for r in results)},
                  open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("saved", args.out)


if __name__ == "__main__":
    main()