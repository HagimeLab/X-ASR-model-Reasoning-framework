"""生成 mlas_bench 用最小模型：单节点 MatMulInteger，M/K/N 全动态。

    python gen_mmi.py            # 输出同目录 mmi.onnx（约 110 B）

A: int8 [M, K]，B: int8 [K, N] → Y: int32 [M, N]。
只用于在和 xkernel 相同的形状上测 ORT（MLAS）的 GMAC/s，不参与任何生产路径。
"""

import os

import onnx
from onnx import TensorProto, helper

node = helper.make_node("MatMulInteger", ["A", "B"], ["Y"])
graph = helper.make_graph(
    [node],
    "mmi",
    [
        helper.make_tensor_value_info("A", TensorProto.INT8, ["M", "K"]),
        helper.make_tensor_value_info("B", TensorProto.INT8, ["K", "N"]),
    ],
    [helper.make_tensor_value_info("Y", TensorProto.INT32, ["M", "N"])],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 8
onnx.checker.check_model(model)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mmi.onnx")
onnx.save(model, out)
print(f"{out}: {len(model.SerializeToString())} bytes")
