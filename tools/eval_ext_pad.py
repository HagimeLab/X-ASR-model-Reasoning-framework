# -*- coding: utf-8 -*-
"""外部视频泛化评测 - 时间窗对齐版（主口径）。

为什么不用整段对比：
  硬字幕只覆盖部分口播（有的片只覆盖 1/3），整段比会把"参考缺失"算成模型插入，
  AI 本地部署那条因此虚高到 280% CER。

做法：
  1) 把字幕段按 gap<GAP、总长<=WIN 合并成"字幕连续窗"
  2) 只在窗内切音频、跑 ASR、与窗内参考比对
  3) 逐窗累计编辑距离与英文命中，再按视频/场景汇总

代价：窗长有限，丢掉跨句上下文；这是口径本身的偏差，报告里要写明。
"""
import argparse
import collections
import json
import os
import re
import sys

import numpy as np
import soundfile as sf

import sys
sys.path.insert(0, r"D:\desktop\models\02_方法与脚本\joint_decoder")

from xasr_joint_decode import PATHS, XasrDecoder, greedy_search

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_joint_dev import content, edist_ops

EN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'\-]*[A-Za-z0-9]|[A-Za-z]{2,}")
GAP = 1.5      # 相邻字幕段间隔超过这个就算断开
WIN = 12.0     # 单窗最长秒数
PAD_L, PAD_R = 0.25, 0.45


def en_words(s):
    return [w.lower() for w in EN_RE.findall(str(s).replace("\u2019", "'"))]


def build_windows(subs_path):
    segs = [json.loads(l) for l in open(subs_path, encoding="utf-8") if l.strip()]
    segs.sort(key=lambda s: s["start"])
    wins, cur = [], None
    for s in segs:
        t = s["text"]
        if not t.strip():
            continue
        if cur is None:
            cur = {"start": s["start"], "end": s["end"], "texts": [t]}
            continue
        # 与当前窗的间隔：用上一段的 end 和这一段 start 比
        gap = s["start"] - cur["end"]
        if gap <= GAP and (s["end"] - cur["start"]) <= WIN:
            cur["end"] = max(cur["end"], s["end"])
            cur["texts"].append(t)
        else:
            wins.append(cur)
            cur = {"start": s["start"], "end": s["end"], "texts": [t]}
    if cur:
        wins.append(cur)
    for w in wins:
        w["ref"] = "".join(w["texts"])
        w["dur"] = max(0.4, w["end"] - w["start"])
    return wins


def audio_profile(x, sr):
    fl = int(0.05 * sr)
    if len(x) < fl:
        return {}
    n = len(x) // fl
    frames = x[:n * fl].reshape(n, fl)
    rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-12)
    p10, p50, p90 = [float(np.percentile(db, q)) for q in (10, 50, 90)]
    return {"rms_db_p10": round(p10, 1), "rms_db_p90": round(p90, 1),
            "snr_proxy_db": round(p90 - p10, 1),
            "clip_ratio": round(float((np.abs(x) > 0.99).mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--model-dir", default=str(PATHS["model_dir"]))
    ap.add_argument("--ctx", default=str(PATHS["ctx_pkl"]))
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--blank-bonus", type=float, default=0.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-win", type=int, default=0, help="调试用：只跑前 N 个窗")
    ap.add_argument("--only", default="", help="只跑指定 bvid，逗号分隔")
    ap.add_argument("--dump", default="", help="把逐窗 ref/hyp 写到这个 json")
    ap.add_argument("--tail-pad", type=float, default=0.5,
                    help="每个窗尾部补静音秒数；大 chunk 模型需要 >= decode_chunk_len 才能吐出最后一个 chunk")
    args = ap.parse_args()

    corpus = json.load(open(os.path.join(args.root, "corpus.json"), encoding="utf-8"))
    todo = [c for c in corpus if "wav" in c]
    if args.only:
        keep = {s.strip() for s in args.only.split(",") if s.strip()}
        todo = [c for c in todo if c["bvid"] in keep]
    print("视频 %d 条" % len(todo))

    dec = XasrDecoder(args.model_dir, args.threads)
    ctx = dec.make_ctx(args.ctx, en_lift=0.0) if args.lam > 0 else None

    per = []
    for vi, c in enumerate(todo, 1):
        d = os.path.join(args.root, c["bvid"])
        wav = c["wav"]
        x, sr = sf.read(wav, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        wins = build_windows(os.path.join(d, "subs.jsonl"))
        if args.max_win:
            wins = wins[:args.max_win]

        acc = collections.Counter()
        hit_tot = collections.Counter()
        win_rows = []
        for w in wins:
            s0 = max(0.0, w["start"] - PAD_L)
            s1 = min(len(x) / sr, w["end"] + PAD_R)
            seg = x[int(s0 * sr):int(s1 * sr)]
            if len(seg) < int(0.3 * sr):
                continue
            seg = np.concatenate([seg, np.zeros(int(args.tail_pad * sr), dtype=np.float32)])
            enc_out = dec.enc.encode(dec.fbank(seg))
            ids = greedy_search(dec.tr, enc_out, ctx=ctx, lam=args.lam, topk=args.topk,
                                center_ctx=True, blank_bonus=args.blank_bonus)
            raw = dec.tr.ids_to_text(ids)

            rf = content(w["ref"])
            hyp = content(raw)
            if not rf:
                continue
            ed, s, dd, ins = edist_ops(rf, hyp)
            acc["edits"] += ed; acc["N"] += len(rf)
            acc["S"] += s; acc["D"] += dd; acc["I"] += ins; acc["n"] += 1
            acc["exact"] += (ed == 0)
            rw = en_words(w["ref"])
            hw = set(en_words(raw))
            hit_tot["ref"] += len(rw)
            hit_tot["hit"] += sum(1 for t in rw if t in hw)
            win_rows.append({"start": round(w["start"], 1), "dur": round(w["dur"], 1),
                             "ref": rf, "hyp": hyp, "ed": ed})

        prof = audio_profile(x, sr)
        cov = sum(w["dur"] for w in wins)
        row = {
            "bvid": c["bvid"], "title": c["title"], "kw": c["kw"], "dur_s": c["dur_s"],
            "windows": acc["n"], "covered_s": round(cov, 1),
            "coverage": round(100 * cov / max(1e-6, c["dur_s"]), 1),
            "ref_len": acc["N"], "edits": acc["edits"],
            "cer": round(100 * acc["edits"] / max(1, acc["N"]), 2),
            "S": acc["S"], "D": acc["D"], "I": acc["I"],
            "exact": acc["exact"],
            "en_ref": hit_tot["ref"], "en_hit": hit_tot["hit"],
            "en_rate": round(100 * hit_tot["hit"] / hit_tot["ref"], 1) if hit_tot["ref"] else None,
            "chars_per_sec_ref": round(acc["N"] / max(1e-6, cov), 2),
        }
        row.update(prof)
        row["avg_win_s"] = round(cov / max(1, acc["n"]), 1)
        row["wins"] = win_rows
        per.append(row)
        print("[%d/%d] %-12s CER=%6.2f%% 窗=%3d 覆盖=%5.1f%% en=%s  %s"
              % (vi, len(todo), c["bvid"], row["cer"], acc["n"], row["coverage"],
                 row["en_rate"], c["title"][:22]), flush=True)

    def agg(rows):
        e = sum(r["edits"] for r in rows); n = sum(r["ref_len"] for r in rows)
        er = sum(r["en_ref"] for r in rows); eh = sum(r["en_hit"] for r in rows)
        return {
            "micro_cer": round(100 * e / max(1, n), 2), "edits": e, "N": n,
            "S": sum(r["S"] for r in rows), "D": sum(r["D"] for r in rows),
            "I": sum(r["I"] for r in rows),
            "exact_win": sum(r["exact"] for r in rows),
            "windows": sum(r["windows"] for r in rows),
            "macro_cer": round(float(np.mean([r["cer"] for r in rows])), 2) if rows else None,
            "en_ref": er, "en_hit": eh,
            "en_rate": round(100 * eh / er, 1) if er else None,
            "dur_min": round(sum(r["dur_s"] for r in rows) / 60.0, 1),
            "covered_min": round(sum(r["covered_s"] for r in rows) / 60.0, 1),
            "videos": len(rows),
        }

    out = {"meta": {"root": args.root, "lam": args.lam, "topk": args.topk,
                    "blank_bonus": args.blank_bonus, "model_dir": args.model_dir,
                    "ctx": args.ctx, "gap": GAP, "win_max": WIN,
                    "ref_source": "ocr_hardsub_windowed",
                    "seg_unit": "subtitle_window(~%ds)" % WIN},
           "overall": agg(per), "by_kw": {}, "per": per}
    for kw in sorted({p["kw"] for p in per}):
        out["by_kw"][kw] = agg([p for p in per if p["kw"] == kw])

    print("\n=== 总览（窗对齐）===")
    for k, v in out["overall"].items():
        print("  %-14s %s" % (k, v))
    print("\n=== 分场景 ===")
    for kw, v in out["by_kw"].items():
        print("  %-10s CER=%5.2f%% en=%s wins=%d cov=%.0fmin"
              % (kw, v["micro_cer"], v["en_rate"], v["windows"], v["covered_min"]))

    outp = args.out or os.path.join(args.root, "ext_eval_win.json")
    with open(outp, "w", encoding="utf-8") as f:
        json.dump({"meta": out["meta"], "overall": out["overall"],
                   "by_kw": out["by_kw"], "per": per}, f, ensure_ascii=False, indent=1)
    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as f:
            json.dump({"per": [{"bvid": p["bvid"], "wins": p["wins"]} for p in per]},
                      f, ensure_ascii=False, indent=1)
        print("逐窗明细 ->", args.dump)
    print("\nsaved", outp)


if __name__ == "__main__":
    main()
