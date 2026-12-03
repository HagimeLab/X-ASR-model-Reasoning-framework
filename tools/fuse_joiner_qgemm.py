#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""joiner.onnx 图手术：DQL + MatMulInteger + Cast + Mul(合 scale) + Add(bias) → com.xasr/QGemm。

动机：joiner 的 joint GEMM 是 [N,512]×[512,5000] int8（B=2.56MB）。ORT CPU EP 对
int8 MatMul 不常驻打包权重，每次调用都要重新 pack B；joiner 每秒音频被调用 ~8 次
（批 8、发射即作废剩余行），打包是 decode 的主要开销之一。QGemm（com.xasr）
在算子内复刻 ORT DQL（per-tensor、round_ties_even）与 requant order0，B 首次
调用时按 K-major sdot 布局预打包并常驻（pack cache，按数据指针命中）。

逐位契约：整数累加精确（i32 无溢出，顺序无关）+ requant 同一次序（qg_align 真机
12/12 ulp0）。采纳前仍须过 L1 token 逐位比对。

注意：QGemm NEON 路径要求 N%16==0（joiner N=5000 不满足，会掉进标量回退慢 ~20×），
因此本脚本把权重/bias 补零到 N=5056（16×316），输出经 Slice 切回 [N,5000]。

用法：
  python tools/fuse_joiner_qgemm.py <joiner.onnx> <out.onnx>
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def main():
    src, dst = sys.argv[1], sys.argv[2]
    m = onnx.load(src)
    g = m.graph

    def one(op, inp=None):
        cands = [n for n in g.node if n.op_type == op
                 and (inp is None or all(n.input[i] == v for i, v in inp.items()))]
        assert len(cands) == 1, f"{op} {inp}: {len(cands)} 个候选"
        return cands[0]

    dql = one('DynamicQuantizeLinear')                       # A 量化
    a_in = dql.input[0]
    mmi = one('MatMulInteger', {0: dql.output[0]})           # joint int8 GEMM
    b_name, bzp_name = mmi.input[1], mmi.input[3]
    cast = one('Cast', {0: mmi.output[0]})                   # int32 → f32
    mul_out = one('Mul', {0: cast.output[0]})                # × (a_scale × b_scale)
    smul = one('Mul', {0: dql.output[1]})
    assert mul_out.input[1] == smul.output[0], 'scale 链不符'
    w_scale_name = smul.input[1]
    add = one('Add', {0: mul_out.output[0]})                 # + bias
    out_name = add.output[0]
    bias_name = add.input[1]

    inits = {i.name for i in g.initializer}
    for nm in (b_name, w_scale_name, bzp_name, bias_name):
        assert nm in inits, f"缺 initializer: {nm}"

    # 输出（graph.output）应挂在 add 上；中间 value_info 清掉
    out_vi = {o.name for o in g.output}
    assert out_name in out_vi, f"graph 输出 {out_vi} 不在链尾 {out_name}"
    dead = {dql.output[0], dql.output[1], dql.output[2], smul.output[0],
            mmi.output[0], cast.output[0], mul_out.output[0]}
    keep_vi = [v for v in g.value_info if v.name not in dead]
    del g.value_info[:]
    g.value_info.extend(keep_vi)

    # A 的 value_info（符号秩 [N,512]）——infer_shape 优先读输入形状
    a_vi = helper.make_tensor_value_info(a_in, TensorProto.FLOAT, ['N', 512])
    g.value_info.append(a_vi)

    drop = {dql.name, smul.name, mmi.name, cast.name, mul_out.name, add.name}
    keep_nodes = [n for n in g.node if n.name not in drop]
    del g.node[:]
    g.node.extend(keep_nodes)

    # 权重/bias 补零到 16 的倍数（QGemm NEON 要求 N%16==0），输出经 Slice 切回 5000
    n_out = 5000
    n_pad = (n_out + 15) // 16 * 16
    init = {i.name: i for i in g.initializer}
    w = numpy_helper.to_array(init[b_name])              # [512, 5000] i8
    bias = numpy_helper.to_array(init[bias_name])        # [5000] f32
    assert w.shape == (512, n_out) and bias.shape == (n_out,), (w.shape, bias.shape)
    w_pad = np.zeros((w.shape[0], n_pad), dtype=np.int8)
    w_pad[:, :n_out] = w
    bias_pad = np.zeros(n_pad, dtype=np.float32)
    bias_pad[:n_out] = bias
    w_name, b_name2 = b_name + '_pad', bias_name + '_pad'
    del g.initializer[:]
    g.initializer.extend([i for i in list(init.values()) if i.name not in (b_name, bias_name)])
    g.initializer.append(numpy_helper.from_array(w_pad, w_name))
    g.initializer.append(numpy_helper.from_array(bias_pad, b_name2))

    slice_ends = helper.make_tensor('qg_slice_ends', TensorProto.INT64,
                                    dims=[2], vals=[2 ** 62, n_out])
    slice_starts = helper.make_tensor('qg_slice_starts', TensorProto.INT64,
                                      dims=[2], vals=[0, 0])
    slice_axes = helper.make_tensor('qg_slice_axes', TensorProto.INT64,
                                    dims=[2], vals=[0, 1])
    g.initializer.extend([slice_starts, slice_ends, slice_axes])
    g.node.append(helper.make_node(
        'QGemm', [a_in, w_name, w_scale_name, bzp_name, b_name2], ['qg_out'],
        name='/output_linear/QGemm', domain='com.xasr'))
    g.node.append(helper.make_node(
        'Slice', ['qg_out', 'qg_slice_starts', 'qg_slice_ends', 'qg_slice_axes'],
        [out_name], name='/output_linear/QGemm_slice'))

    if not any(o.domain == 'com.xasr' for o in m.opset_import):
        m.opset_import.append(helper.make_opsetid('com.xasr', 1))

    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print('done %s -> %s' % (src, dst))
    for n in g.node:
        print('  %-14s %s' % (n.op_type, n.name))


if __name__ == '__main__':
    main()
