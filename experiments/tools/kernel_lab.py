#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""内核方向验证实验台（2026-11-21）：静态 QDQ / fp16 路线的模型制备。

子命令：
  simfp32   对 fp32 原始 encoder 做 onnxsim（固定 x=[1,205,80]），作为后续转换底座
  calib     用真实音频驱动 fp32 流式 encoder，逐块导出 (x + 115 状态 + pl) 校准样本
  qdq       静态 QDQ 量化（只量化 MatMul，Conv 留 fp32，per-channel 权重）
  fp16full  全 fp16（io 保持 fp32，框架零改动）
  fp16mix   生产动态 int8 模型里的 fp32 部分（Conv 等）转 fp16

用法示例：
  python tools/kernel_lab.py simfp32
  python tools/kernel_lab.py calib --audio work_kernel/calib_audio --max-chunks 80
  python tools/kernel_lab.py qdq
  python tools/kernel_lab.py fp16full
  python tools/kernel_lab.py fp16mix
"""
import argparse
import glob
import os
import time
import wave
from collections import Counter

import numpy as np
import onnx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "work_kernel")
MODELS = os.path.join(WORK, "models")
FP32_SRC = os.path.join(ROOT, "models_1920", "eval_dir", "encoder.onnx")
FP32_SIM = os.path.join(MODELS, "enc_fp32_sim.onnx")
PROD_SIM = os.path.join(ROOT, "models_1920_int8", "sim", "encoder.onnx")


def op_hist(model):
    return Counter(n.op_type for n in model.graph.node)


def save_with_meta(src_meta, model, dst):
    """onnxconverter_common 转换后核验 metadata（T / decode_chunk_len 等）不丢。"""
    del src_meta
    onnx.save(model, dst)
    m = onnx.load(dst)
    kv = {p.key: p.value for p in m.metadata_props}
    print("saved %s  %.1f MB  nodes=%d  T=%s shift=%s"
          % (dst, os.path.getsize(dst) / 1e6, len(m.graph.node),
             kv.get("T"), kv.get("decode_chunk_len")))
    top = ", ".join("%s:%d" % (k, v) for k, v in op_hist(m).most_common(8))
    print("  ops:", top)


def cmd_simfp32(_args):
    import onnxsim
    t0 = time.time()
    m = onnx.load(FP32_SRC)
    print("src nodes=%d" % len(m.graph.node))
    s, ok = onnxsim.simplify(m, overwrite_input_shapes={"x": [1, 205, 80]})
    assert ok, "onnxsim failed"
    save_with_meta(None, s, FP32_SIM)
    print("simfp32 done %.1fs" % (time.time() - t0))


# ---------- kaldi fbank（对齐 crates/xasr-core/src/fbank.rs，校准用） ----------

def hz2mel(f):
    return 1127.0 * np.log(1.0 + np.maximum(f, 1e-6) / 700.0)


def mel_matrix(num_bins=80, padded=512, sr=16000, low=20.0, high=7600.0):
    nfft = padded // 2 + 1
    lo, hi = hz2mel(low), hz2mel(high)
    step = (hi - lo) / (num_bins + 1)
    centers = lo + np.arange(num_bins + 2) * step
    freq = np.arange(nfft) * sr / padded
    mel = hz2mel(freq)
    mat = np.zeros((num_bins, nfft))
    for m in range(num_bins):
        l, c, r = centers[m], centers[m + 1], centers[m + 2]
        up = (mel > l) & (mel <= c)
        dn = (mel > c) & (mel < r)
        mat[m, up] = (mel[up] - l) / (c - l)
        mat[m, dn] = (r - mel[dn]) / (r - c)
    return mat


def fbank(wave_f32):
    sr, fl, fs = 16000, 400, 160
    n = (len(wave_f32) + fs // 2) // fs
    need_left = fl // 2 - fs // 2  # 120
    last_end = (n - 1) * fs - need_left + fl
    need_right = max(0, last_end - len(wave_f32))
    pad = np.pad(wave_f32.astype(np.float64), (need_left, need_right), mode="reflect")
    k = np.arange(fl)
    win = (0.5 - 0.5 * np.cos(2 * np.pi * k / (fl - 1))) ** 0.85
    mel = mel_matrix()
    eps = float(np.finfo(np.float32).eps)
    out = np.empty((n, 80), dtype=np.float32)
    for i in range(n):
        x = pad[i * fs:i * fs + fl].copy()
        x -= x.mean()
        y = x.copy()
        y[0] = x[0] * (1 - 0.97)
        y[1:] = x[1:] - 0.97 * x[:-1]
        y *= win
        spec = np.fft.rfft(y, n=512)
        power = spec.real ** 2 + spec.imag ** 2
        acc = mel @ power
        out[i] = np.log(np.maximum(acc, eps)).astype(np.float32)
    return out


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return data.astype(np.float32) / 32768.0


def cmd_calib(args):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(FP32_SIM, so, providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map
    T, shift = int(meta["T"]), int(meta["decode_chunk_len"])
    print("model T=%d shift=%d" % (T, shift))
    state_names = [i.name for i in sess.get_inputs() if i.name not in ("x", "processed_lens")]
    out_names = [o.name for o in sess.get_outputs()]
    os.makedirs(args.out, exist_ok=True)
    total = 0
    for wav in sorted(glob.glob(os.path.join(args.audio, "*.wav"))):
        feat = fbank(read_wav(wav))
        states = {}
        for inp in sess.get_inputs():
            if inp.name in ("x", "processed_lens"):
                continue
            shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
            states[inp.name] = np.zeros(shape, dtype=np.float32)
        pl, cnt = 0, 0
        base = os.path.splitext(os.path.basename(wav))[0]
        while pl + T <= len(feat) and cnt < args.max_chunks:
            feeds = {"x": feat[pl:pl + T][None].astype(np.float32),
                     "processed_lens": np.array([pl], dtype=np.int64)}
            feeds.update(states)
            np.savez(os.path.join(args.out, "%s_%04d.npz" % (base, cnt)), **feeds)
            outs = sess.run(out_names, feeds)
            for name, val in zip(out_names, outs):
                if name.startswith("new_"):
                    sname = name[4:]
                    # new_processed_lens 不是状态（int64），回填会污染 feeds
                    if sname in states:
                        states[sname] = val.astype(states[sname].dtype)
            pl += shift
            cnt += 1
        total += cnt
        print("%s: %d chunks (frames=%d)" % (base, cnt, len(feat)))
    print("calib total %d chunks -> %s" % (total, args.out))


class NpzReader:
    def __init__(self, d):
        self.files = sorted(glob.glob(os.path.join(d, "*.npz")))
        self.i = 0

    def get_next(self):
        if self.i >= len(self.files):
            return None
        f = self.files[self.i]
        self.i += 1
        with np.load(f) as z:
            return {k: z[k] for k in z.files}

    def rewind(self):
        self.i = 0


def cmd_qdq(args):
    import shutil
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    t0 = time.time()
    # ORT 的 C++ shape-inference 会在模型旁写 *-inferred.onnx 临时文件，
    # 中文路径会写失败（与 MinGW ld 同类问题），量化全程走 ASCII 目录。
    ascii_dir = r"C:\xasr-target\kernel"
    os.makedirs(ascii_dir, exist_ok=True)
    src = os.path.join(ascii_dir, "enc_fp32_sim.onnx")
    tmp_out = os.path.join(ascii_dir, "enc_qdq.onnx")
    shutil.copyfile(FP32_SIM, src)
    dst = os.path.join(MODELS, "enc_qdq.onnx")
    reader = NpzReader(args.calib)
    print("calib samples:", len(reader.files))
    # 直接传 ModelProto：绕过 ORT C++ shape-inference 的临时文件路径
    # （该路径在中文环境/部分模型上会丢 opset_import）。模型已经 onnxsim 定形。
    quantize_static(
        model_input=onnx.load(src),
        model_output=tmp_out,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["MatMul"],
        per_channel=True,
        reduce_range=False,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        extra_options={"WeightSymmetric": True, "ActivationSymmetric": False},
    )
    shutil.copyfile(tmp_out, dst)
    m = onnx.load(dst)
    save_with_meta(None, m, dst)
    print("qdq done %.1fs" % (time.time() - t0))


def cmd_fp16full(_args):
    from onnxconverter_common import float16
    t0 = time.time()
    m = onnx.load(FP32_SIM)
    m16 = float16.convert_float_to_float16(m, keep_io_types=True)
    save_with_meta(None, m16, os.path.join(MODELS, "enc_fp16.onnx"))
    print("fp16full done %.1fs" % (time.time() - t0))


def cmd_fp16mix(_args):
    from onnxconverter_common import float16
    t0 = time.time()
    m = onnx.load(PROD_SIM)
    # DynamicQuantizeLinear 的 ONNX 类型约束只收 fp32：留在 fp32 岛，
    # 转换器自动在边界插 Cast，其余 fp32 计算（Conv 等）转 fp16。
    m16 = float16.convert_float_to_float16(
        m, keep_io_types=True, op_block_list=["DynamicQuantizeLinear"])
    save_with_meta(None, m16, os.path.join(MODELS, "enc_mm_fp16.onnx"))
    print("fp16mix done %.1fs" % (time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("simfp32")
    p = sub.add_parser("calib")
    p.add_argument("--audio", default=os.path.join(WORK, "calib_audio"))
    p.add_argument("--out", default=os.path.join(WORK, "calib"))
    p.add_argument("--max-chunks", type=int, default=80)
    p = sub.add_parser("qdq")
    p.add_argument("--calib", default=os.path.join(WORK, "calib"))
    sub.add_parser("fp16full")
    sub.add_parser("fp16mix")
    args = ap.parse_args()
    {"simfp32": cmd_simfp32, "calib": cmd_calib, "qdq": cmd_qdq,
     "fp16full": cmd_fp16full, "fp16mix": cmd_fp16mix}[args.cmd](args)


if __name__ == "__main__":
    main()