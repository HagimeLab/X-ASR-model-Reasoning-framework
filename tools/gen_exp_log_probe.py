#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成 Exp/Log 探针模型：input X[1,N] -> yexp=Exp(X), ylog=Log(Abs(X)+1e-4)。
用于设备端比对 ORT 实际 Exp/Log 输出 vs bionic libm expf/logf 是否逐位一致。
"""
import numpy as np
import onnx
from onnx import helper, TensorProto

N = 24001
# 覆盖真实激活范围：Exp 输入多为负（-|k1-z|），Log 输入多为正（k0+exp）。
xs = np.linspace(-30.0, 30.0, N).astype(np.float32)
# 追加密集采样临界区（exp 接近 0、log 接近 1）
extra = np.concatenate([
    np.linspace(-2.0, 2.0, 4001),
    np.linspace(0.5, 2.0, 3001),
    np.linspace(-12.0, -0.01, 2001),
]).astype(np.float32)
xs = np.concatenate([xs, extra]).astype(np.float32)
N = xs.size

X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, N])
yexp = helper.make_tensor_value_info("yexp", TensorProto.FLOAT, [1, N])
ylog = helper.make_tensor_value_info("ylog", TensorProto.FLOAT, [1, N])
eps = helper.make_tensor("eps", TensorProto.FLOAT, [], [1e-4])
n_exp = helper.make_node("Exp", ["X"], ["yexp"], name="exp0")
n_abs = helper.make_node("Abs", ["X"], ["ax"], name="abs0")
n_add = helper.make_node("Add", ["ax", "eps"], ["lx"], name="add0")
n_log = helper.make_node("Log", ["lx"], ["ylog"], name="log0")
g = helper.make_graph([n_exp, n_abs, n_add, n_log], "exp_log_probe",
                      [X], [yexp, ylog], initializer=[eps])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
m.ir_version = 9
onnx.checker.check_model(m)
out = r"D:\desktop\加速推理框架\work_kernel\models\exp_log_probe.onnx"
onnx.save(m, out)
np.save(r"D:\desktop\加速推理框架\work_kernel\models\probe_xs.npy", xs)
xs.tofile(r"D:\desktop\加速推理框架\work_kernel\models\probe_xs.bin")
print("saved", out, "N=", N)