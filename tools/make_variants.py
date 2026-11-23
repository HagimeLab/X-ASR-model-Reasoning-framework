#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成 ext_easy_60s 的裁剪/噪声/增益变体，用于 A 方案多输入精度稳定性验收。"""
import wave
import os
import numpy as np

D = r"D:\desktop\加速推理框架\work_kernel\calib_audio"


def info(f):
    w = wave.open(os.path.join(D, f))
    print(f, w.getnframes() / w.getframerate(), w.getframerate(), w.getnchannels())
    w.close()


for f in ["ext_easy_60s.wav", "ext_kali.wav", "v3.wav", "v4.wav"]:
    info(f)

w = wave.open(os.path.join(D, "ext_easy_60s.wav"))
sr = w.getframerate()
n = w.getnframes()
x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float64) / 32768.0
w.close()
rng = np.random.default_rng(7)


def save(name, s):
    s = np.clip(s, -1, 1)
    ww = wave.open(os.path.join(D, name), "wb")
    ww.setnchannels(1)
    ww.setsampwidth(2)
    ww.setframerate(sr)
    ww.writeframes((s * 32767).astype(np.int16).tobytes())
    ww.close()
    print("saved", name, len(s) / sr)


save("e_crop10_40.wav", x[10 * sr:40 * sr])
save("e_crop20_60.wav", x[20 * sr:60 * sr])
save("e_noise.wav", x + rng.normal(0, 0.005, len(x)))
save("e_gain05.wav", x * 0.5)