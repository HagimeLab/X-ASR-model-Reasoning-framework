#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 fp32 ONNX 动态量化成 int8（对齐 epoch99 的导出方式：MatMul + Conv）。

用法：
  python tools/quantize_onnx.py <src.onnx> <dst.onnx> [--ops MatMul,Conv]
"""
import argparse
import os
import time

from onnxruntime.quantization import QuantType, quantize_dynamic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--ops", default="MatMul,Conv")
    args = ap.parse_args()

    ops = [s.strip() for s in args.ops.split(",") if s.strip()]
    t0 = time.time()
    quantize_dynamic(
        model_input=args.src,
        model_output=args.dst,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=ops,
        per_channel=False,
    )
    print("done %s -> %s  %.1f MB -> %.1f MB  %.1fs"
          % (args.src, args.dst,
             os.path.getsize(args.src) / 1e6,
             os.path.getsize(args.dst) / 1e6,
             time.time() - t0))


if __name__ == "__main__":
    main()
