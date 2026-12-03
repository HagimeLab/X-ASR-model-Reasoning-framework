#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""量化"算子融合程度"：把 base（未融合）与 combo / combo_ly 逐项对齐。

三个口径：
  1. 节点口径：融合后节点数 / 融合前节点数，以及吸收掉的节点数（净减少）
  2. 类别口径：elementwise、布局搬运（Reshape/Transpose/Slice/Concat/...）、融合算子各自还剩多少
  3. 算力口径：融合只吃 elementwise/布局，MatMul/Conv 的 MAC 一次都没少——用来提醒"融合度"不等于"加速度"

用法：
  python tools/fusion_coverage.py
"""
import collections
import os
import sys

import onnx
from onnx import shape_inference

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = [
    ("base (int8+onnxsim)", os.path.join(ROOT, "models_1920_int8", "sim", "encoder.onnx")),
    ("combo (Swoosh)", os.path.join(ROOT, "models_1920_int8_swoosh_combo", "sim", "encoder.onnx")),
    ("combo_ly (+LayoutChain)", os.path.join(ROOT, "models_1920_int8_swoosh_combo_ly", "sim", "encoder.onnx")),
]

EW = {"Sub", "Add", "Mul", "Div", "Max", "Min", "Abs", "Neg", "Exp", "Log", "Sqrt",
      "Where", "Equal", "Greater", "Less", "Sigmoid", "Tanh", "Pow", "Clip", "Cast",
      "Erf", "Reciprocal", "Floor", "Ceil", "Round"}
LAYOUT = {"Reshape", "Transpose", "Slice", "Concat", "Squeeze", "Unsqueeze", "Gather",
          "GatherElements", "Split", "Tile", "Expand", "Shape", "ConstantOfShape", "Flatten"}
HEAVY = {"MatMul", "Gemm", "Conv", "ConvTranspose", "ConvInteger", "MatMulInteger",
         "DynamicQuantizeLinear"}


def is_fused(op, domain):
    if domain and domain not in ("", "ai.onnx", "ai.onnx.ml"):
        return True
    return op.startswith(("Swoosh", "LayoutChain", "EwChain", "QGemm", "xasr"))


def count(path):
    m = onnx.load(path, load_external_data=False)
    c = collections.Counter()
    fused = collections.Counter()
    for n in m.graph.node:
        if is_fused(n.op_type, n.domain):
            fused[n.op_type] += 1
        else:
            c[n.op_type] += 1
    tot = sum(c.values()) + sum(fused.values())
    cat = collections.Counter()
    for op, k in c.items():
        if op in EW:
            cat["elementwise"] += k
        elif op in LAYOUT:
            cat["layout"] += k
        elif op in HEAVY:
            cat["heavy(MatMul/Conv)"] += k
        else:
            cat["other"] += k
    cat["fused(custom)"] = sum(fused.values())
    return tot, cat, fused, c


def main():
    rows = []
    for name, p in MODELS:
        if not os.path.exists(p):
            print("MISSING", p)
            continue
        tot, cat, fused, plain = count(p)
        rows.append((name, tot, cat, fused, plain))

    hdr = "%-26s %7s %10s %11s %10s %8s %9s" % (
        "模型", "nodes", "elementwise", "layout搬运", "heavy", "other", "融合算子")
    print(hdr)
    print("-" * len(hdr))
    for name, tot, cat, fused, _ in rows:
        print("%-26s %7d %10d %11d %10d %8d %9d" % (
            name, tot, cat["elementwise"], cat["layout"], cat["heavy(MatMul/Conv)"],
            cat["other"], cat["fused(custom)"]))

    if len(rows) >= 2:
        b_name, b_tot, b_cat, _, _ = rows[0]
        print("\n相对 %s：" % b_name)
        print("%-26s %8s %8s %10s %10s %10s" % ("模型", "节点净减", "降幅", "elementwise", "layout", "融合算子"))
        for name, tot, cat, fused, _ in rows[1:]:
            d = b_tot - tot
            print("%-26s %8d %7.1f%% %10d→%-4d %8d→%-4d %8d" % (
                name, d, 100.0 * d / b_tot,
                b_cat["elementwise"], cat["elementwise"],
                b_cat["layout"], cat["layout"], cat["fused(custom)"]))

        # 融合覆盖率：被吸收的 elementwise + layout
        for name, tot, cat, fused, _ in rows[1:]:
            absorbed_ew = b_cat["elementwise"] - cat["elementwise"]
            absorbed_ly = b_cat["layout"] - cat["layout"]
            base_fusible = b_cat["elementwise"] + b_cat["layout"]
            print("\n%s：" % name)
            print("  可融合面(base elementwise+layout) = %d" % base_fusible)
            print("  已吸收 elementwise %d (%.1f%%)、layout %d (%.1f%%) → 合计 %.1f%%" % (
                absorbed_ew, 100.0 * absorbed_ew / max(1, b_cat["elementwise"]),
                absorbed_ly, 100.0 * absorbed_ly / max(1, b_cat["layout"]),
                100.0 * (absorbed_ew + absorbed_ly) / max(1, base_fusible)))
            print("  剩余未融合：elementwise %d、layout %d、heavy %d、other %d" % (
                cat["elementwise"], cat["layout"], cat["heavy(MatMul/Conv)"], cat["other"]))
            print("  融合算子明细：%s" % dict(fused))

    # 算力口径
    for name, p in MODELS[1:2]:
        if not os.path.exists(p):
            continue
        m = shape_inference.infer_shapes(onnx.load(p, load_external_data=False))
        inits = {i.name: i for i in m.graph.initializer}
        macs = 0
        for n in m.graph.node:
            if n.op_type in ("MatMul", "MatMulInteger") and n.input[1] in inits:
                w = inits[n.input[1]].dims
                # 无形状推理时的保守估法：用权重 K*N，M 从 value_info 取
                macs += int(w[-2] * w[-1])
        print("\n%s：MatMul 权重总量 K*N = %.1f M（融合没有减少任何一次乘加）" % (name, macs / 1e6))


if __name__ == "__main__":
    main()
