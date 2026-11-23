# -*- coding: utf-8 -*-
"""精度验收（最终口径）：端侧整轨输出 vs 独立云端 ASR 逐字稿。

参考：analyze_audio 云端转写（unified_transcript.txt，去说话人/时间戳行）。
假设：xasr-cli track 输出（base.json / d.json）。
口径：全文归一化（仅 CJK+字母数字，小写）后编辑距离 / 参考字数。
注意：参考本身是另一套 ASR（非人工金标准），CER 是两套系统的分歧率，
是真实错误率的上界估计；音乐/无语音区的幻觉计入插入。

用法：python tools/eval_vs_cloud.py
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_track_cer import content, edist

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "tests", "acc_20261119")
NOTES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notes")
SPK = re.compile(r"^@说话人\s*\d+\s*\d{2}:\d{2}\s*$")
VIDS = [
    ("BV1JRsw66E1s", "7709832056293313763", "财经讲解·五险一金", 201),
    ("BV1VBs76qE16", "7709832494258916606", "口语对话·乐园规则维权", 358),
    ("BV1b2sK6aEJ9", "7709832995695660267", "喜剧独白·西游脑洞", 128),
]


def ref_text(note_id):
    p = os.path.join(NOTES, note_id, "unified_transcript.txt")
    lines = [l.strip() for l in open(p, encoding="utf-8")]
    return "".join(l for l in lines if l and not SPK.match(l))


def main():
    per = []
    for bv, nid, genre, dur in VIDS:
        d = os.path.join(ROOT, bv)
        base = json.load(open(os.path.join(d, "base.json"), encoding="utf-8"))
        bp = os.path.join(d, "base.json")
        dp = os.path.join(d, "d.json")
        identical = open(bp, "rb").read() == open(dp, "rb").read()
        hyp = "".join(s["t"] for s in base)
        rf = content(ref_text(nid))
        hp = content(hyp)
        ed, s, dd, ins = edist(rf, hp)
        cer = round(100 * ed / max(1, len(rf)), 2)
        row = {"bvid": bv, "genre": genre, "dur_s": dur,
               "ref_chars": len(rf), "hyp_chars": len(hp),
               "cer": cer, "S": s, "D": dd, "I": ins,
               "bit_identical": identical, "hyp_segs": len(base),
               "ref": rf, "hyp": hp}
        per.append(row)
        print("%-12s %-22s CER=%6.2f%% 参考%d字 识别%d字 S=%d D=%d I=%d 逐位一致=%s"
              % (bv, genre, cer, len(rf), len(hp), s, dd, ins, identical))
    e = sum(r["cer"] * r["ref_chars"] / 100 for r in per)
    n = sum(r["ref_chars"] for r in per)
    overall = {"videos": len(per), "ref_chars": n,
               "micro_cer": round(100 * e / max(1, n), 2),
               "macro_cer": round(sum(r["cer"] for r in per) / len(per), 2),
               "all_bit_identical": all(r["bit_identical"] for r in per),
               "audio_total_s": sum(r["dur_s"] for r in per)}
    print("\n=== 总览 ===")
    for k, v in overall.items():
        print("  %-18s %s" % (k, v))
    out = {"meta": {"ref_source": "cloud_asr_transcript(analyze_audio)",
                    "note": "参考为独立云端 ASR，非人工金标准；CER 为系统分歧率（真实错误率上界）",
                    "norm": "仅CJK+字母数字，小写，全文对齐"},
           "overall": overall, "per": per}
    op = os.path.join(ROOT, "report_cloud.json")
    json.dump(out, open(op, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", op)


if __name__ == "__main__":
    main()