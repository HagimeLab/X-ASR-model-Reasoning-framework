#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""统计 encoder 每 chunk 的 MAC 数（roofline 分析用）。

MatMul/MatMulInteger: prod(A.shape) × B.shape[-1]
Conv: prod(out_spatial) × out_ch × prod(kernel) × in_ch/group
Gemm: M×K×N

用法：python tools/roofline.py <encoder.onnx>
"""
import sys
from collections import Counter, defaultdict

import numpy as np
import onnx


def main():
    path = sys.argv[1]
    m = onnx.load(path)
    # 补齐 onnxsim 丢掉的 value_info（内存推理，避开中文路径临时文件问题）
    m = onnx.shape_inference.infer_shapes(m)
    g = m.graph
    shapes = {}
    for vi in list(g.value_info) + list(g.input) + list(g.output):
        t = vi.type.tensor_type
        if t.HasField("shape"):
            shapes[vi.name] = [d.dim_value for d in t.shape.dim]
    for init in g.initializer:
        shapes[init.name] = list(init.dims)

    macs = defaultdict(int)
    nodes = Counter()
    missing = []
    for n in g.node:
        nodes[n.op_type] += 1
        if n.op_type in ("MatMul", "MatMulInteger", "Gemm"):
            a, b = n.input[0], n.input[1]
            if a not in shapes or b not in shapes:
                missing.append((n.name, n.op_type))
                continue
            sa, sb = shapes[a], shapes[b]
            if n.op_type == "Gemm":
                macs[n.op_type] += sa[-2] * sa[-1] * sb[-1]
            else:
                macs[n.op_type] += int(np.prod(sa)) * sb[-1]
        elif n.op_type == "Conv":
            w = shapes.get(n.input[1])
            o = shapes.get(n.output[0])
            if w is None or o is None:
                missing.append((n.name, n.op_type))
                continue
            attrs = {a.name: a for a in n.attribute}
            group = attrs["group"].i if "group" in attrs else 1
            kernel = attrs["kernel_shape"].ints if "kernel_shape" in attrs else w[2:]
            # o = [N, C_out, spatial...]；每个输出点 = kernel × C_in/group 次 MAC
            macs["Conv"] += int(np.prod(o[2:])) * o[1] * int(np.prod(kernel)) * (w[1])
    total = sum(macs.values())
    print("nodes:", dict(nodes.most_common(10)))
    for k, v in sorted(macs.items(), key=lambda kv: -kv[1]):
        print("%-16s %12d MACs/chunk  (%.1f%%)" % (k, v, 100.0 * v / total))
    print("TOTAL            %12d MACs/chunk = %.2f GMAC" % (total, total / 1e9))
    if missing:
        print("missing shapes:", missing[:5], "..." if len(missing) > 5 else "")


if __name__ == "__main__":
    main()