# L0 实测：3840ms chunk 在测试机 + GIme 里的真实收益

日期：2026-12-03　设备：M600 Pro（20210188 / Android 11 / 12 核 / 无 i8mm）
口径：同一二进制（`xasr-cli-new` = 当前 main）、同一段 `ext_easy_60s.wav`、交替 A/B。
App 侧走 `Android.asrSelfTestTrack()` 自检路径（TrackBuilder → JNI），结果读 `XASR_SELFTEST` 与 `.track_debug`。

---

## 一句话结论

**3840 的提速是真的（encode −8~9%、App 整轨 −7%），成本几乎为零——一份现成的 3840 包，
补一个 onnxsim 就能用。**
唯一副作用是**字幕条变长**（约 8 秒一条），原因见 §四：App 本来就按设计剥掉标点再上屏，
而 3840 这份包的模型输出标点更少，断句点变少、只能吃到 `MAX_CUE=40` 的硬切上限。
这不是精度问题，也不是不可用；是一个"要不要把每条字幕调短一点"的产品旋钮。

---

## 一、先踩到的坑：这份 3840 包没走 onnxsim

| | 1920（生产 base） | 3840（现成包） | 3840 + onnxsim |
|---|---:|---:|---:|
| encoder 节点 | 6,249 | **12,099** | 6,259 |
| `Shape` 节点 | 192 | 574 | 192 |
| `Cast` | 331 | 546 | 331 |
| 加载（CLI，4T） | 3.25 s | **8.1 s** | 3.25 s |
| metadata | `onnxsim.*` 齐全 | 无 | T=397 / chunk=384 保留 |

`onnxsim --overwrite-input-shape x:1,397,80` 删掉 5,843 个节点（与 1920 的 5,893 同量级），
**加载从 8.1 s 回到 3.3 s**，输出文本与简化前逐字相同（305 tokens，全同）。
> 这就是 11-17 那轮"App 净收益仅 4~7%"里被吃掉的一半：每段白付 4.8 s 加载，短片段直接亏。

---

## 二、CLI A/B（同二进制、交替跑）

| 线程 | 1920 encode | 3840+sim encode | 差 |
|---|---|---|---:|
| 4T（App 档位） | 7754 / 7885 / 8153 / 8332 ms | 7157 / 7247 / 7384 / 7423 ms | **−8.9%**（中位 8019→7303） |
| 6T | 8208 / 8781 ms | 7773 / 7973 ms | **−7.8%** |

（这台机当前比 11-24 定档时慢 15% 左右，绝对值不可跨日引用，只看同轮比值。）

### 二-b、12-03 复测（每种配置 5~6 轮，交替并换序，抵消漂移）

| 线程 | 1920 encode（ms） | 3840+sim encode（ms） | 中位差 | 均值差 |
|---|---|---|---:|---:|
| 4T | 8344 / 8511 / 8533 / 8796 / 9804（中位 8533） | 7525 / 7651 / 7765 / 7828 / 9465（中位 7765） | **−9.0%** | −8.5% |
| 6T | 7941 / 8179 / 8367 / 8467 / 8667 / 8771（中位 8417） | 6764 / 6876 / 7099 / 7115 / 7129 / 7418（中位 7107） | **−15.6%** | −15.9% |

- decode 两版持平（1920 753~840 ms / 3840 737~816 ms），fbank、加载也持平 —— **收益全部在 encoder**。
- 含加载的总时长：4T 13019→12271 ms（−5.7%）、6T 12551→11239 ms（−10.5%）。
- 两版文本每轮完全相同（确定性），互比 CER 1.67%（见 §四）。
- 当天整机偏慢（1920 4T 8.5 s，11-24 是 7.2~7.6 s），且 6T 在 1920 上已无优势；
  查过 `scaling_max_freq` 无降频帽（全部 2.0 GHz / schedutil）、电池 33.1 ℃、USB 充电中，
  属整机状态漂移，不是模型问题。**结论只取比值。**

---

## 三、App 内自检（4T，60 s，含加载）

| 模型 | 加载 | track | rtf | 总计 |
|---|---:|---:|---:|---:|
| 1920 base（现装） | 3.13 / 3.77 s | 8.38 / 8.43 s | 0.140 / 0.141 | 11.6 / 12.2 s |
| 3840 原始包 | 8.07 / 8.16 / 8.49 s | 7.66 / 7.74 / 8.04 s | 0.128 ~ 0.134 | 15.7 / 15.9 / 16.5 s |
| **3840 + onnxsim** | **3.05 / 3.22 / 3.24 s** | **7.66 / 7.79 / 7.88 s** | **0.128 ~ 0.131** | **10.7 / 11.0 / 11.1 s** |

- **track 本身 −7%（8.4 s → 7.8 s）**，与 CLI 的 −8~9% 一致；
- 加载修好后 App 总计 −7%（11.9 s → 11.0 s），10 分钟视频摊薄后接近 −8%；
- 未简化时总计 **+35%**——同一份模型，只因少了 onnxsim。

### 三-b、12-03 App 内同会话 A/B（同一台机、同一天、连跑）

口径：`Android.asrSelfTestTrack()` → `buildTrackCb`，内置 `files/asr/test60.pcm` 60 s，
`threads=4 batch=8 spin=true`（App cpuset 下 DeviceProfile 只给 4 线程）。

| 模型 | load | track | rtf | 段数 |
|---|---:|---:|---:|---:|
| 1920 base | 3222 / 3234 / 3237 ms | 8274 / 8319 / 8474 ms（中位 8319） | 0.138 ~ 0.141 | 16 |
| **3840 + onnxsim** | 3223 / 3277 / 3316 ms | **7289 / 7329 / 7414 ms（中位 7329）** | **0.121 ~ 0.124** | 13 |

- **track −11.9%**（8319 → 7329 ms），端到端（load+track）−7.6%（11.50 → 10.62 s）；
- 加载两版持平（3.2~3.3 s），说明 onnxsim 那份 3840 已经和 1920 一样"干净"；
- 段数 16 → 13：标点少导致 `MAX_CUE=40` 硬切兜底生效，每条字幕更长（约 8 s）。
- logcat `XASR_SELFTEST` 在该构建下无输出，改读 `files/asr/.track_debug` 取数（脚本仍可用，但 JS 回调因页面重载会丢）。

---

## 四、唯一副作用：字幕条变长（不是精度问题）

先纠正上一版的判断口径：**App 导出字幕本来就不带标点**——`TrackPost.stripPunct` 按
`，。！？：；、,.!?;:` 全量剥掉，这是产品上有意为之的过滤。所以"标点密度低"既不是缺陷，
也不影响用户看到的文字。

标点在这条链路上只有一个作用：**断句信号**。真实链路是

1. Rust `build_track_cb(max_chars=18)`：按端点或满 18 字硬切碎片；
2. `TrackPost.refine`：先按句末标点（`。！？；`）合并成整句，再按句内标点（`，、：`）切块，
   每块 ≤ `MAX_CUE = 40` 字；**没有标点可切时，只能吃 40 字硬切兜底**。

3840 现成包的模型输出标点稀少，于是字幕条吃满 40 字上限：

| 转写 | 字数 | 标点数 | 密度 |
|---|---:|---:|---:|
| 1920 base | 378 | 24（，13 / 。9） | 6.3% |
| 3840 现成包 | 312 | **1** | **0.3%** |

App 内实测切条：3840 `[0.3-8.3] [8.3-16.1] [16.1-24.3]` → 8 秒一条、13 段并成 8 段；
1920 是 3.5~4 秒一条。**文字本身可用，只是每条变长。**

为什么标点少：这份包来自 11-17 的独立微调（`model_info.txt`: dev WER 4.74%），
不是现在 1920 生产包同源的 `fintuned_with_punctuation.pt`。

> **已核（12-03）：不是丢字。** 378 vs 312 的差全是空白与标点 token 的排版差
> （1920 的输出每个 token 之间有空格、标点单列）。剥掉空白+标点后：
> 1920 = **299 字**、3840 = **301 字**、编辑距离 **5**、互比 **CER 1.67%**。
> 差异只有 4 处：3840 头部多一个"来说"；"双卡双带→双卡双代"；`wifi/WiFi`、`W→W` 大小写。
> 复现：`python tools/cer_pair.py o1920.txt o3840.txt`。
> 剩下没答的是"哪版更准"——互比 CER 只能证明等价，判定谁更好要跑带参考的外部集
> （21.06% 基线原脚本 `tools/eval_ext_pad.py` 依赖的 `xasr_joint_decode.py` 已不存在，要重搭）。

---

## 五、下一步：只剩"要不要 8 秒一条"

1. **接受现状（成本 0）**：文字可用、速度 −7%，直接打包。App 侧换 `encoder.onnx` +
   改 `AsrModels` 的 size/sha256/`MODEL_TAG`，`TRACK_VER` +1 让旧字幕轨失效重算。
2. **嫌长就调 App，不动模型（成本 0）**：`MAX_CUE` 40 → 24，8 秒变 ~5 秒；
   代价是无标点处会硬断（可能切在词中间，中文没有空格兜着）。
3. **要自然断句才重导（成本高）**：用带标点 checkpoint 重导 3840，再 onnxsim + inline。
   ```bash
   python tools/export_chunk_xasr.py \
     --ckpt D:/desktop/models/X-ASR-main/X-ASR-zh-en/zipformer/checkpoint/fintuned_with_punctuation.pt \
     --repo-zipformer "D:/desktop/models/X-ASR-main/X-ASR-zh-en/zipformer" \
     --out D:/desktop/加速推理框架/models_3840_pt \
     --chunk-size 384
   ```
   判据：track ≤7.9 s（60 s、4T、App 内）、外部 8 条 CER ≤21.06%、标点密度 ≥5%（只看断句质量）。
4. **导出后必跑 onnxsim**（`x:1,397,80`）并把 encoder inline 回单文件——这是本轮唯一的隐形门槛，
   不跑就是加载 8 s、总时长 +35%。

## 六、复现

```powershell
# 机型/模型
adb shell getprop ro.product.model
adb push <3840 包> /data/local/tmp/xasr/m3840/
# CLI A/B（设备端）
adb shell "sh /data/local/tmp/xasr/ab2.sh"     # 4T×4 对 + 6T×2 对，交替
# App 内自检（debug 包 + WebView devtools）
adb forward tcp:9333 localabstract:webview_devtools_remote_<pid>
python tools/cdp_eval.py "Android.asrSelfTestTrack(); 'go'"
adb logcat -s XASR_SELFTEST | grep TRACK
adb shell "run-as com.fan.shuatiku tail -12 files/asr/.track_debug"
```

> `cdp_eval.py` 已改为优先挑 `appassets` 那个页面（之前会连到抖音页，`Android` 未定义）。
> App 侧换模型不走重装包：`run-as com.fan.shuatiku` 直接替换 `files/asr/xasr/*`，
> 备份在 `/data/local/tmp/xasr/appbak/`（测完已还原 1920）。

## 七、正式化（12-03 已改 GIme 源码 + 装机验证）

改了什么（`D:\desktop\GIme`，未 commit，工作区本就有大量他人改动）：

| 文件 | 改动 |
|---|---|
| `AsrModels.java` | `MODEL_URL` → `.../v1.1.8/gime-asr-xasr-3840ms-int8.zip`；`MODELS` 的 size `169811057`、sha256 `0f7c9c45…73edc33`、zip 名同步 |
| `SubsStore.java` | `MODEL_TAG` → `xasr-3840ms-int8`，`TRACK_VER` 1 → **2**（旧字幕轨失效重算） |
| `TrackPost.java` | `MAX_CUE` 40 → **24**（一条字幕约 4.6 s，跟实时链路观感接上） |
| `TrackBuilder.java` | 注释口径改成 3840 |

包：`dist/gime-asr-xasr-3840ms-int8.zip`（ZIP_STORED，4 个文件在根目录），
`size=169,811,057`、`sha256=0f7c9c45e5aeb2081718ca650b0cd1f6feae7144c349a829ecdebdb1d73edc33`。

装机验证（`assembleDebug` → `install -r`，模型文件沿用设备上已换好的 3840）：

| 轮次 | load | track（native） | rtf | 成品 cue |
|---|---:|---:|---:|---|
| 1 | 3042 ms | 7158 ms | 0.119 | 24 字 / 4.6~4.8 s |
| 2 | 3149 ms | 7277 ms | 0.121 | 同上 |
| 3 | 3155 ms | 7282 ms | 0.121 | 同上 |

（`XASR_SELFTEST` 里 `ms=10555` 是 load+track 合计，不是 track 变慢。）

**未完成的一步（必须做，否则线上 404）**：把 zip 传到 GitHub Release `v1.1.8` 的资产位
`gime-asr-xasr-3840ms-int8.zip`；release 构建优先走 Gitee `v1.1.8-models`，还要按 20 MB
切卷上传（`GPART`）。传之前本机 debug 包能用（模型文件已在 `files/asr/xasr/`）。
