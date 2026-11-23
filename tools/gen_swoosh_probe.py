"""生成 SwooshR 12 节点序列探针图 + 输入 bin。
常量取自 /conv/conv.3 簇：c0=1.0, k1=0.0, k0=1.0, k4=0.08, c5=0.3132616877555847
用法：python gen_swoosh_probe.py
"""
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

C0, K1, K0, K4, C5 = 1.0, 0.0, 1.0, 0.08, 0.3132616877555847
N = 40000

xs = np.concatenate([
    np.linspace(-100.0, 100.0, 32000, dtype=np.float32),
    np.linspace(-1.0, 1.0, 4000, dtype=np.float32),
    np.linspace(-0.02, 0.02, 4000, dtype=np.float32),
]).astype(np.float32)
xs.tofile(r"D:\desktop\加速推理框架\work_kernel\swoosh_xs.bin")
print("xs", xs.size, "range", xs.min(), xs.max())

def cst(name, v):
    return numpy_helper.from_array(np.array(v, dtype=np.float32), name)

inits = [cst("C0", C0), cst("K1", K1), cst("K0", K0), cst("K4", K4), cst("C5", C5)]
nodes = [
    helper.make_node("Sub", ["X", "C0"], ["z"]),
    helper.make_node("Mul", ["X", "K4"], ["mul"]),
    helper.make_node("Max", ["K1", "z"], ["mx"]),
    helper.make_node("Sub", ["K1", "z"], ["sub1"]),
    helper.make_node("Abs", ["sub1"], ["abs"]),
    helper.make_node("Neg", ["abs"], ["neg"]),
    helper.make_node("Exp", ["neg"], ["e"]),
    helper.make_node("Add", ["K0", "e"], ["add"]),
    helper.make_node("Log", ["add"], ["l"]),
    helper.make_node("Add", ["mx", "l"], ["add1"]),
    helper.make_node("Sub", ["add1", "mul"], ["sub2"]),
    helper.make_node("Sub", ["sub2", "C5"], ["Y"]),
]
graph = helper.make_graph(
    nodes, "swoosh_probe",
    [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, N])],
    [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, N])],
    initializer=inits,
)
m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
m.ir_version = 10
onnx.checker.check_model(m)
onnx.save(m, r"D:\desktop\加速推理框架\work_kernel\swoosh_probe.onnx")
print("saved swoosh_probe.onnx")
