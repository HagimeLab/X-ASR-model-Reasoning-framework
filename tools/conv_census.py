#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""统计 encoder/decoder 里的 Conv 家族：分组方式、核大小、通道、等价 GEMM 形状与 MAC 量。

用途：判断"Conv 留 fp32"这笔账里，有多少是可以用 int8 GEMM 表达的（1x1 / im2col），
多少是 depthwise（GEMM 表达不了，sdot 帮不上忙），并按 MAC 占比排序，给出值得上机的形状。

用法：
  python tools/conv_census.py models_1920_int8_swoosh_combo/sim/encoder.onnx [--top 12]
"""
import sys
from collections import defaultdict

import numpy as np
import onnx
from onnx import shape_inference


def dims(vi):
    if vi is None or not vi.type.HasField("tensor_type"):
        return None
    d = vi.type.tensor_type.shape.dim
    out = []
    for x in d:
        out.append(x.dim_value if x.HasField("dim_value") else -1)
    return out


def main():
    path = sys.argv[1]
    top = 12
    if "--top" in sys.argv:
        top = int(sys.argv[sys.argv.index("--top") + 1])

    m = onnx.load(path)
    try:
        m = shape_inference.infer_shapes(m)
    except Exception as e:  # noqa: BLE001
        print("shape_inference failed: %s (继续用已有 value_info)" % e)

    shapes = {}
    for coll in (m.graph.input, m.graph.value_info, m.graph.output):
        for vi in coll:
            shapes[vi.name] = dims(vi)

    inits = {i.name: i for i in m.graph.initializer}

    def attr(node, name, default=None):
        for a in node.attribute:
            if a.name == name:
                return a
        return default

    rows = []
    for n in m.graph.node:
        if n.op_type not in ("Conv", "ConvTranspose"):
            continue
        if not n.input:
            continue
        xs = shapes.get(n.input[0])
        ys = shapes.get(n.output[0])
        wname = n.input[1]
        wshape = list(inits[wname].dims) if wname in inits else None
        if wshape is None and len(n.input) > 1:
            wshape = shapes.get(wname)
        if xs is None or ys is None or wshape is None:
            continue
        g = 1
        a = attr(n, "group")
        if a is not None:
            g = a.i
        ks = attr(n, "kernel_shape")
        if ks is not None:
            kernel = list(ks.ints)
        else:
            kernel = wshape[2:]
        strides = [1] * len(kernel)
        st = attr(n, "strides")
        if st is not None:
            strides = list(st.ints)
        if n.op_type == "Conv":
            cout, cin_g = wshape[0], wshape[1]
            cin = cin_g * g
            kvol = int(np.prod(kernel))
            m_out = int(np.prod(ys[2:])) if len(ys) > 2 else 1
            macs = m_out * cout * cin_g * kvol
            if g > 1 and cin_g == 1:
                kind = "depthwise"
                gemm = None
            elif g == 1 and kvol == 1:
                kind = "pointwise"
                gemm = (m_out, cin, cout)
            elif g == 1:
                kind = "im2col"
                gemm = (m_out, cin * kvol, cout)
            else:
                kind = "grouped"
                gemm = None
        else:
            kind = "convT"
            gemm = None
            macs = 0
        rows.append(dict(name=n.name, kind=kind, g=g, k=kernel, s=strides,
                         cin=xs[1] if len(xs) > 1 else -1, cout=ys[1] if len(ys) > 1 else -1,
                         M=m_out if n.op_type == "Conv" else -1, macs=macs, gemm=gemm))

    agg = defaultdict(lambda: [0, 0])
    for r in rows:
        agg[r["kind"]][0] += r["macs"]
        agg[r["kind"]][1] += 1
    tot = sum(v[0] for v in agg.values()) or 1

    print("%-10s %4s %14s %6s" % ("kind", "n", "MACs", "share"))
    for kind, (macs, cnt) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
        print("%-10s %4d %14d %5.1f%%" % (kind, cnt, macs, 100.0 * macs / tot))

    gemm_rows = [r for r in rows if r["gemm"]]
    gemm_macs = sum(r["macs"] for r in gemm_rows)
    print("\n可用 GEMM 表达（pointwise+im2col）：%d 个节点，占 Conv MAC %.1f%%" % (len(gemm_rows), 100.0 * gemm_macs / tot))

    # 按 (M,K,N) 去重，取 MAC 最大的前 top 个
    by_shape = {}
    for r in gemm_rows:
        key = r["gemm"]
        e = by_shape.setdefault(key, dict(macs=0, n=0, kind=r["kind"], k=r["k"]))
        e["macs"] += r["macs"]
        e["n"] += 1
    top_rows = sorted(by_shape.items(), key=lambda kv: -kv[1]["macs"])[:top]

    print("\n%-20s %9s %10s %8s %s" % ("M,K,N", "nodes", "MACs", "kind", "kernel"))
    for (mm, kk, nn), e in top_rows:
        print("%-20s %9d %10d %8s %s" % ("%d,%d,%d" % (mm, kk, nn), e["n"], e["macs"], e["kind"], e["k"]))
    print("\n生成上机数据：")
    print("  python tools/qg_bench_gen.py <out_dir> --fp32 " +
          " ".join("%d,%d,%d" % k for k, _ in top_rows))


if __name__ == "__main__":
    main()
