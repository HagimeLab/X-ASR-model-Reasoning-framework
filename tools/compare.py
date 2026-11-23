#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比 Rust 与 Python 参考实现的转储。退出码 0 = 完全对齐。

用法：
  python tools/compare.py tests/out/<case>_py tests/out/<case>_rs
"""
import json
import os
import struct
import sys

import numpy as np


def read_bin(path, magic):
    with open(path, "rb") as f:
        got = f.read(4)
        if got != magic:
            raise SystemExit(f"{path}: magic {got!r} != {magic!r}")
        frames, dim = struct.unpack("<II", f.read(8))
        data = np.frombuffer(f.read(), dtype="<f4")
    if data.size != frames * dim:
        raise SystemExit(f"{path}: 数据长度 {data.size} != {frames}x{dim}")
    return data.reshape(frames, dim)


def diff(a, b, label):
    if a.shape != b.shape:
        return f"FAIL {label}: shape {a.shape} vs {b.shape}"
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    mx = float(d.max()) if d.size else 0.0
    mean = float(d.mean()) if d.size else 0.0
    ok = mx <= 1e-4
    return f"{'PASS' if ok else 'FAIL'} {label}: max_abs={mx:.3e} mean_abs={mean:.3e} shape={a.shape}"


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    py_dir, rs_dir = sys.argv[1], sys.argv[2]
    lines = []
    ok = True

    for name, magic in [("fbank.bin", b"XFB1"), ("enc.bin", b"XEN1")]:
        a = read_bin(os.path.join(py_dir, name), magic)
        b = read_bin(os.path.join(rs_dir, name), magic)
        line = diff(a, b, name)
        ok &= line.startswith("PASS")
        lines.append(line)

    with open(os.path.join(py_dir, "tokens.json"), encoding="utf-8") as f:
        py = json.load(f)
    with open(os.path.join(rs_dir, "tokens.json"), encoding="utf-8") as f:
        rs = json.load(f)

    ids_ok = py["ids"] == rs["ids"]
    text_ok = py["text"] == rs["text"]
    ok &= ids_ok and text_ok
    lines.append(f"{'PASS' if ids_ok else 'FAIL'} token_ids: py={len(py['ids'])} rs={len(rs['ids'])}")
    if not ids_ok:
        for i, (a, b) in enumerate(zip(py["ids"], rs["ids"])):
            if a != b:
                lines.append(f"  first diff @{i}: py={a} rs={b}")
                break
    lines.append(f"{'PASS' if text_ok else 'FAIL'} text")
    if not text_ok:
        lines.append(f"  py: {py['text']}")
        lines.append(f"  rs: {rs['text']}")
    lines.append(f"meta py: fbank={py['fbank_frames']} enc={py['enc_frames']} | rs: fbank={rs['fbank_frames']} enc={rs['enc_frames']}")

    print("\n".join(lines))
    print("RESULT", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
