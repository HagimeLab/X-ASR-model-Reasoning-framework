#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""合并「大 chunk vs 160ms」两次外部评测，输出逐片与汇总对比。

用法：
  python tools/summarize_chunk_ab.py tests/out/ext_pad160_rest.json tests/out/ext_pad160_kali.json \
      tests/out/ext_pad1920_rest.json tests/out/ext_pad1920_kali.json
"""
import json
import sys


def load(paths):
    rows = {}
    for p in paths:
        d = json.load(open(p, encoding="utf-8"))
        for r in d["per"]:
            rows[r["bvid"]] = r
    return rows


def agg(rows):
    e = sum(r["edits"] for r in rows.values())
    n = sum(r["ref_len"] for r in rows.values())
    er = sum(r["en_ref"] for r in rows.values())
    eh = sum(r["en_hit"] for r in rows.values())
    return {
        "edits": e,
        "N": n,
        "cer": 100.0 * e / max(1, n),
        "S": sum(r["S"] for r in rows.values()),
        "D": sum(r["D"] for r in rows.values()),
        "I": sum(r["I"] for r in rows.values()),
        "windows": sum(r["windows"] for r in rows.values()),
        "en_rate": 100.0 * eh / max(1, er),
        "videos": len(rows),
    }


def main():
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    a = load(sys.argv[1:3])
    b = load(sys.argv[3:5])
    common = sorted(set(a) & set(b))
    a = {k: a[k] for k in common}
    b = {k: b[k] for k in common}
    ga, gb = agg(a), agg(b)

    print("| bvid | 参考字数 | 160ms CER | 1920ms CER | delta |")
    print("|---|---|---|---|---|")
    for k in sorted(common, key=lambda x: -a[x]["ref_len"]):
        print("| %s | %d | %.2f%% | %.2f%% | %+.2f |"
              % (k, a[k]["ref_len"], a[k]["cer"], b[k]["cer"], b[k]["cer"] - a[k]["cer"]))
    print()
    print("| 口径 | 视频 | 参考字数 | 窗数 | micro CER | S/D/I | 英文命中 |")
    print("|---|---|---|---|---|---|---|")
    for name, g in [("160ms", ga), ("1920ms", gb)]:
        print("| %s | %d | %d | %d | **%.2f%%** | %d/%d/%d | %.1f%% |"
              % (name, g["videos"], g["N"], g["windows"], g["cer"], g["S"], g["D"], g["I"], g["en_rate"]))
    print()
    print("delta CER = %+.2f pp (1920ms - 160ms)" % (gb["cer"] - ga["cer"]))
    better = sum(1 for k in common if b[k]["cer"] < a[k]["cer"])
    print("逐片更好: %d/%d" % (better, len(common)))


if __name__ == "__main__":
    main()
