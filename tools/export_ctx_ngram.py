#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 ctx_ngram pkl 导出成 Rust 可直读的紧凑二进制。

格式（小端）：
  magic  "XNG1"
  u32    vocab_size
  f32    uni_total
  u32    n_uni  ; 然后 n_uni  条 (u32 key, f32 logp)   按 key 升序
  u32    n_bi   ; 然后 n_bi   条 (u64 key, f32 logp)   按 key 升序
  u32    n_tri  ; 然后 n_tri  条 (u64 key, f32 logp)   按 key 升序

bi  key = a<<32 | b           （a=前一个 token，b=当前 token）
tri key = (a<<42) | (b<<21) | c   （vocab 5000 < 2^21）
"""
import argparse
import math
import pickle
import struct


def load(path):
    class _P(pickle.Unpickler):
        def find_class(self, module, name):
            raise pickle.UnpicklingError("ctx_ngram: primitives only")

    with open(path, "rb") as f:
        return _P(f).load()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkl")
    ap.add_argument("out")
    args = ap.parse_args()

    d = load(args.pkl)
    uni = d["uni"]
    bi = d["bi"]
    tri = d["tri"]
    vocab_size = int(d.get("vocab_size", max(uni) + 1))
    uni_total = int(d["uni_total"])

    uni_rows = sorted((int(k), float(v)) for k, v in uni.items())
    bi_rows = []
    for k, v in bi.items():
        a, b = k.split("\t")
        bi_rows.append(((int(a) << 32) | int(b), float(v)))
    bi_rows.sort()
    tri_rows = []
    for k, v in tri.items():
        a, b, c = k.split("\t")
        key = (int(a) << 42) | (int(b) << 21) | int(c)
        tri_rows.append((key, float(v)))
    tri_rows.sort()

    with open(args.out, "wb") as f:
        f.write(b"XNG1")
        f.write(struct.pack("<IfI", vocab_size, float(uni_total), len(uni_rows)))
        for k, v in uni_rows:
            f.write(struct.pack("<If", k, v))
        f.write(struct.pack("<I", len(bi_rows)))
        for k, v in bi_rows:
            f.write(struct.pack("<Qf", k, v))
        f.write(struct.pack("<I", len(tri_rows)))
        for k, v in tri_rows:
            f.write(struct.pack("<Qf", k, v))

    print("vocab=%d uni_total=%d uni=%d bi=%d tri=%d"
          % (vocab_size, uni_total, len(uni_rows), len(bi_rows), len(tri_rows)))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
