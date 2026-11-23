# -*- coding: utf-8 -*-
"""整轨输出 CER 评测（时间窗对齐口径）+ 新旧库一致性检查。

参考：B 站官方 AI 字幕（subs.json，相对参考非金标准）。
假设：xasr-cli track 输出 [{"s","e","t"}]。

口径与 eval_ext_pad.py 对齐：参考段按 gap<=1.5s、窗长<=12s 合并成窗，
只在有参考的窗内比对（避开无字幕的 BGM/片头片尾），窗左右各扩 0.25/0.45s。
假设句按时间重叠归入唯一窗（最大重叠），窗外文本不计插入。
归一化：仅保留 CJK 与字母数字（小写），去标点空白。

用法：python tools/eval_track_cer.py --root tests/acc_20261119 \
          --base-name base.json --opt-name d.json --out tests/acc_20261119/report.json
"""
import argparse
import json
import os
import re

GAP, WIN = 1.5, 12.0
PAD_L, PAD_R = 0.25, 0.45
KEEP = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")


def content(s):
    return "".join(KEEP.findall(str(s))).lower()


def edist(ref, hyp):
    """返回 (编辑距离, S, D, I)。"""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j - 1], dp[i - 1][j], dp[i][j - 1])
    i, j = n, m
    s = d = ins = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            s += 1; i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            d += 1; i -= 1
        else:
            ins += 1; j -= 1
    return dp[n][m], s, d, ins


def build_windows(segs):
    segs = sorted(segs, key=lambda x: x["s"])
    wins, cur = [], None
    for s in segs:
        t = s["t"].strip()
        if not t:
            continue
        if cur is None:
            cur = {"start": s["s"], "end": s["e"], "texts": [t]}
            continue
        if s["s"] - cur["end"] <= GAP and s["e"] - cur["start"] <= WIN:
            cur["end"] = max(cur["end"], s["e"])
            cur["texts"].append(t)
        else:
            wins.append(cur)
            cur = {"start": s["s"], "end": s["e"], "texts": [t]}
    if cur:
        wins.append(cur)
    for w in wins:
        w["ref"] = "".join(w["texts"])
        w["s0"] = w["start"] - PAD_L
        w["s1"] = w["end"] + PAD_R
    return wins


def assign_hyp(wins, hyp):
    """每条假设句归入时间重叠最大的窗；无重叠则丢弃（无参考区）。"""
    buckets = [[] for _ in wins]
    for h in hyp:
        best, best_ov = -1, 0.0
        for k, w in enumerate(wins):
            ov = min(h["e"], w["s1"]) - max(h["s"], w["s0"])
            if ov > best_ov:
                best, best_ov = k, ov
        if best >= 0:
            buckets[best].append(h)
    for b in buckets:
        b.sort(key=lambda x: x["s"])
    return buckets


def eval_video(subs, hyp):
    wins = build_windows(subs)
    buckets = assign_hyp(wins, hyp)
    acc = {"edits": 0, "N": 0, "S": 0, "D": 0, "I": 0, "n": 0, "exact": 0}
    rows = []
    for w, b in zip(wins, buckets):
        rf = content(w["ref"])
        hp = content("".join(h["t"] for h in b))
        if not rf:
            continue
        ed, s, d, ins = edist(rf, hp)
        acc["edits"] += ed; acc["N"] += len(rf)
        acc["S"] += s; acc["D"] += d; acc["I"] += ins
        acc["n"] += 1; acc["exact"] += (ed == 0)
        rows.append({"start": round(w["start"], 1), "ref": rf, "hyp": hp, "ed": ed})
    cer = round(100 * acc["edits"] / max(1, acc["N"]), 2)
    return cer, acc, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--base-name", default="base.json")
    ap.add_argument("--opt-name", default="d.json")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    per = []
    for bvid in sorted(os.listdir(args.root)):
        d = os.path.join(args.root, bvid)
        if not os.path.isdir(d):
            continue
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
        subs = json.load(open(os.path.join(d, "subs.json"), encoding="utf-8"))
        bp = os.path.join(d, args.base_name)
        op = os.path.join(d, args.opt_name)
        if not os.path.isfile(bp) or not os.path.isfile(op):
            print("skip", bvid, "(缺输出)")
            continue
        base = json.load(open(bp, encoding="utf-8"))
        opt = json.load(open(op, encoding="utf-8"))
        identical = open(bp, "rb").read() == open(op, "rb").read()
        if not subs:
            print("skip", bvid, "(无参考字幕)")
            continue
        cer_b, acc_b, rows_b = eval_video(subs, base)
        cer_o, acc_o, rows_o = eval_video(subs, opt)
        row = {"bvid": bvid, "title": meta["title"], "tname": meta.get("tname", ""),
               "dur_s": meta["duration"], "ref_segs": len(subs),
               "windows": acc_b["n"], "ref_len": acc_b["N"],
               "cer_base": cer_b, "cer_opt": cer_o,
               "S": acc_b["S"], "D": acc_b["D"], "I": acc_b["I"],
               "exact": acc_b["exact"], "bit_identical": identical,
               "hyp_segs": len(base), "wins": rows_b}
        per.append(row)
        print("%-12s CER base=%6.2f%% opt=%6.2f%% 窗=%3d 字=%5d 逐位一致=%s  %s"
              % (bvid, cer_b, cer_o, acc_b["n"], acc_b["N"], identical, meta["title"][:26]))

    e = sum(r["ref_len"] * r["cer_base"] / 100 for r in per)
    n = sum(r["ref_len"] for r in per)
    overall = {"videos": len(per), "ref_chars": n,
               "micro_cer": round(100 * e / max(1, n), 2),
               "macro_cer": round(sum(r["cer_base"] for r in per) / max(1, len(per)), 2),
               "all_bit_identical": all(r["bit_identical"] for r in per)}
    print("\n=== 总览 ===")
    for k, v in overall.items():
        print("  %-18s %s" % (k, v))
    outp = args.out or os.path.join(args.root, "report.json")
    json.dump({"meta": {"ref_source": "bilibili_ai_subtitle", "gap": GAP, "win_max": WIN,
                        "note": "参考为 B 站自家 ASR，非人工金标准；CER 是相对口径"},
               "overall": overall, "per": per},
              open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", outp)


if __name__ == "__main__":
    main()