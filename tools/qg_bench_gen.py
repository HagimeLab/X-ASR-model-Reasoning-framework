#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成 qg_bench 测试目录：s<N>/meta.txt + A.bin + B.bin + bias.bin + ref.onnx。

ref.onnx 是与 encoder in_proj / joiner 相同的动态量化链：
  A_f32 → DynamicQuantizeLinear → MatMulInteger(B_i8) → Cast → Mul(合 scale) → Add(bias)
ORT 加载时会把它融合成 DynamicQuantizeMatMul（MLAS 内核）——正好是要对比的对手。

用法：
  python tools/qg_bench_gen.py <out_dir> M1,K1,N1 [M2,K2,N2 ...] [--fp32]
  --fp32 额外生成 ref_f32.onnx（A@W+bias，纯 fp32 MatMul），用于量 "int8 内核 / fp32 内核" 的比值。
例（in_proj 代表形状 + joiner 校准形状）：
  python tools/qg_bench_gen.py /data/local/tmp/xasr/qg2 96,192,2432 96,384,2432 96,512,1536 8,512,5008
"""
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def gen(out_dir, m, k, n, fp32_ref=False):
    rng = np.random.default_rng(m * 1000 + k)
    a = (rng.standard_normal((m, k)) * 0.7).astype(np.float32)
    w = (rng.standard_normal((k, n)) * 0.05).astype(np.float32)
    w_scale = float(np.abs(w).max() / 127.0)
    w_q = np.clip(np.round(w / w_scale), -127, 127).astype(np.int8)
    bias = (rng.standard_normal(n) * 0.02).astype(np.float32)

    d = os.path.join(out_dir, f"s{m}_{k}_{n}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "meta.txt"), "w") as f:
        f.write(f"{m} {k} {n}\n{w_scale}\n")
    a.astype(np.float32).tofile(os.path.join(d, "A.bin"))
    w_q.tofile(os.path.join(d, "B.bin"))
    bias.tofile(os.path.join(d, "bias.bin"))

    a_scale = helper.make_tensor_value_info("A", TensorProto.FLOAT, [m, k])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [m, n])
    nodes = [
        helper.make_node("DynamicQuantizeLinear", ["A"],
                         ["q", "as", "az"], name="dql"),
        helper.make_node("MatMulInteger", ["q", "wq", "az", "wz"],
                         ["acc"], name="mmi"),
        helper.make_node("Cast", ["acc"], ["accf"], to=TensorProto.FLOAT, name="cast"),
        helper.make_node("Mul", ["accf", "ws"], ["scaled"], name="mul"),
        helper.make_node("Add", ["scaled", "bias"], ["Y"], name="add"),
    ]
    inits = [
        numpy_helper.from_array(w_q, "wq"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "wz"),
        numpy_helper.from_array(np.array(w_scale, dtype=np.float32), "ws"),
        numpy_helper.from_array(bias, "bias"),
    ]
    graph = helper.make_graph(nodes, "qg_ref", [a_scale], [y], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, os.path.join(d, "ref.onnx"))

    if fp32_ref:
        # 纯 fp32 对手：A @ W + bias，ORT 走 MLAS SGEMM（Conv 若被改写成 GEMM 后能拿到的最好参照）
        n_f32 = [
            helper.make_node("MatMul", ["A", "W"], ["mm"], name="mm"),
            helper.make_node("Add", ["mm", "bias"], ["Y"], name="add"),
        ]
        inits_f32 = [
            numpy_helper.from_array(w.astype(np.float32), "W"),
            numpy_helper.from_array(bias, "bias"),
        ]
        g_f32 = helper.make_graph(n_f32, "qg_ref_f32", [a_scale], [y], inits_f32)
        m_f32 = helper.make_model(g_f32, opset_imports=[helper.make_opsetid("", 13)])
        m_f32.ir_version = 8
        onnx.checker.check_model(m_f32)
        onnx.save(m_f32, os.path.join(d, "ref_f32.onnx"))
    print("s%d_%d_%d  a_scale~%.3f" % (m, k, n, float(np.abs(a).max())))


def main():
    out = sys.argv[1]
    fp32_ref = "--fp32" in sys.argv
    specs = [s for s in sys.argv[2:] if not s.startswith("--")]
    os.makedirs(out, exist_ok=True)
    for spec in specs:
        m, k, n = (int(x) for x in spec.split(","))
        gen(out, m, k, n, fp32_ref)


if __name__ == "__main__":
    main()
