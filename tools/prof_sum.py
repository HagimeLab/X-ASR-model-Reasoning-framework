#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""聚合 ORT chrome-trace profile：按算子类型汇总耗时。

用法：python tools/prof_sum.py <profile.json> --chunks 32 [--gemm-macs 1.2e9]
--gemm-macs 传入每 chunk MatMul 类 MAC 数时，额外输出 GEMM 达成 GMAC/s。
"""
import argparse
import json
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--chunks", type=int, default=32)
    ap.add_argument("--gemm-macs", type=float, default=0)
    args = ap.parse_args()
    with open(args.profile, encoding="utf-8") as f:
        data = json.load(f)
    events = data if isinstance(data, list) else data.get("traceEvents", [])
    by_op = defaultdict(int)
    cnt = defaultdict(int)
    for e in events:
        if e.get("cat") == "Node" and "dur" in e:
            op = e.get("args", {}).get("op_name") or e.get("name", "?")
            by_op[op] += e["dur"]
            cnt[op] += 1
    total = sum(by_op.values())
    print("total node time: %.1f ms  (%d chunks → %.1f ms/chunk)"
          % (total / 1000, args.chunks, total / 1000 / args.chunks))
    gemm_us = 0
    for op, us in sorted(by_op.items(), key=lambda kv: -kv[1]):
        print("%-24s %9.1f ms  %5.1f%%  n=%d  %.2f ms/chunk"
              % (op, us / 1000, 100.0 * us / total, cnt[op], us / 1000 / args.chunks))
        if op in ("MatMulInteger", "MatMul", "QLinearMatMul", "Gemm", "QGemm"):
            gemm_us += us
    if args.gemm_macs > 0 and gemm_us > 0:
        gmacs = args.gemm_macs / (gemm_us / args.chunks / 1e6) / 1e9
        print("GEMM share: %.1f%%  achieved: %.1f GMAC/s (per chunk %.2f GMAC / %.1f ms)"
              % (100.0 * gemm_us / total, gmacs, args.gemm_macs / 1e9, gemm_us / args.chunks / 1000))


if __name__ == "__main__":
    main()