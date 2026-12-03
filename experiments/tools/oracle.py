#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Python 参考实现的 oracle 转储：fbank / encoder 输出 / token id，用于 Rust 移植的逐位对齐。

用法：
  python tools/oracle.py tests/data/ext_easy.wav tests/out/ext_easy_py
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np
import soundfile as sf

MODELS = r"D:\desktop\models"
REF_DIR = os.path.join(MODELS, "02_方法与脚本", "joint_decoder")
sys.path.insert(0, REF_DIR)

from xasr_joint_decode import KaldiFbank, StreamingEncoder, Transducer, greedy_search  # noqa: E402


def model_paths(model_dir):
    def pick(stem, prefer):
        exact = os.path.join(model_dir, stem + ".onnx")
        if os.path.exists(exact):
            return exact
        cands = [f for f in os.listdir(model_dir)
                 if f.startswith(stem) and f.endswith(".onnx") and all(p in f for p in prefer)]
        if not cands:
            raise SystemExit(f"找不到 {stem}*.onnx in {model_dir}")
        cands.sort(key=len)
        return os.path.join(model_dir, cands[0])

    return pick("encoder", ["int8"]), pick("decoder", []), pick("joiner", ["int8"])


def write_bin(path, magic, frames, dim, data):
    with open(path, "wb") as f:
        f.write(magic)
        f.write(struct.pack("<II", frames, dim))
        f.write(np.asarray(data, dtype=np.float32).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("outdir")
    ap.add_argument("--model-dir", default=os.path.join(
        MODELS, "01_模型权重与部署包", "基线_线上发布版_epoch99"))
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    wave, sr = sf.read(args.wav, dtype="float32")
    assert sr == 16000, f"需要 16k，当前 {sr}"

    enc_p, dec_p, join_p = model_paths(args.model_dir)
    tokens_p = os.path.join(args.model_dir, "tokens.txt")

    t0 = time.time()
    fbank = KaldiFbank()
    feat = fbank(wave)
    t1 = time.time()
    enc = StreamingEncoder(enc_p, args.threads)
    enc_out = enc.encode(feat)
    t2 = time.time()
    tr = Transducer(dec_p, join_p, tokens_p, args.threads)
    ids = greedy_search(tr, enc_out, lam=0.0)
    t3 = time.time()
    text = tr.ids_to_text(ids)

    write_bin(os.path.join(args.outdir, "fbank.bin"), b"XFB1", feat.shape[0], feat.shape[1], feat.reshape(-1))
    write_bin(os.path.join(args.outdir, "enc.bin"), b"XEN1", enc_out.shape[0], enc_out.shape[1], enc_out.reshape(-1))
    with open(os.path.join(args.outdir, "tokens.json"), "w", encoding="utf-8") as f:
        json.dump({"ids": [int(i) for i in ids], "text": text,
                   "fbank_frames": int(feat.shape[0]), "enc_frames": int(enc_out.shape[0])},
                  f, ensure_ascii=False, indent=1)
    print(json.dumps({
        "wav": args.wav, "audio_s": round(len(wave) / 16000.0, 2),
        "fbank_frames": int(feat.shape[0]), "enc_frames": int(enc_out.shape[0]),
        "tokens": len(ids), "text": text,
        "fbank_ms": round((t1 - t0) * 1000), "encode_ms": round((t2 - t1) * 1000),
        "decode_ms": round((t3 - t2) * 1000),
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
