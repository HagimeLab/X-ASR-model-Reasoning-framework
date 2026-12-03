# X-ASR 端侧推理框架

X-ASR（Zipformer-Transducer，5000 词表、带标点）的完整离线字幕链路，用 Rust 实现：

```
音频 → fbank → 流式 encoder（115 状态）→ transducer greedy → 字级时间戳 → SRT
```

两种形态：

- **桌面 CLI**：`decode` / `stream` / `track`，用于对齐验证、基准测试、整轨出字幕
- **Android JNI**：`libxasr_jni.so`，作为 GIme 的第二引擎，失败自动回退 sherpa

当前状态：**桌面与 Android 均已跑通；`enc_combo` 是生产候选，尚未正式发版**。
历史实验全文（24 轮、135KB）归档在 [`docs/EXPERIMENTS_FULL.md`](./docs/EXPERIMENTS_FULL.md)。

---

## 状态摘要

| 指标 | 现役 base | 生产候选 combo |
|---|---|---|
| 60s encode（M600 Pro，4T） | 8.2~8.7s | 7.2~7.6s |
| encode RTF | 0.136~0.145 | 0.120~0.127（6T 下 0.104~0.111） |
| 10 分钟视频 | ~100s encode + 7s decode | 同量级，−10% 左右 |
| 精度 | 外部 8 条 CER 21.06% | **完全一致**（encoder 逐位、8 输入 token 全同） |
| encoder 体积 | 154.6 MB | 154.6 MB |
| 模型加载 | 3.5s | 3.3s |

关键事实：**加速来自模型导出与量化策略，不来自“用 Rust 重写框架”**。
同模型下 Rust 与 sherpa-onnx 差距 ≤2%；1920ms 大 chunk、MatMul-int8/Conv-fp32、onnxsim 才是 60s encode 口径 9.4× 的来源；整片与端到端口径见 [`docs/PERF_BOUNDARY.md`](./docs/PERF_BOUNDARY.md) 附录。

---

## 架构

```
crates/xasr-kernels   com.xasr 自定义算子（Swoosh / LayoutChain / EwChain / QGemm）
        ↑
crates/xasr-core      fbank / encoder / transducer / stream / srt / wav / device
        ↑
crates/xasr-cli       桌面 CLI（decode/stream/track + examples 探针）
crates/xasr-jni       Android JNI（create/feed/finish/buildTrackCb/cut/reset/destroy）
```

- `xasr-kernels` 只依赖 `ort`，不反向依赖核心链路；生产可用 feature 裁剪：

  ```powershell
  cargo build --release -p xasr-jni --no-default-features --features swoosh,layout
  ```

- 融合模型必须在运行时注册 `com.xasr` 域；标准 sherpa AAR 不含该域。
- 线程策略在 `xasr-core::device`：`在线核/2`，clamp 3..=6；≥38℃→4、≥42℃→3。真机实测大核亲和无收益（M600 Pro 可用核仅 0-7、大核 2 个）：CLI `--pin` 保留作诊断，JNI 默认关、`setPinAffinity(true)` 可开；A/B 脚本：`pwsh scripts/pin_ab.ps1 -Bin <android-cli>`。joiner 会话线程 App 内保持 1（track 交错管线多线程反而慢），离线 decode 可 `--join-threads 4`。

---

## 构建

本机无 MSVC/Windows SDK，使用 **GNU 工具链 + Strawberry MinGW**：

- `rust-toolchain.toml` → `stable-x86_64-pc-windows-gnu`
- `.cargo/config.toml` → linker `C:\Strawberry\c\bin\x86_64-w64-mingw32-gcc.exe`
- MinGW `ld` 打不开中文路径 → 构建产物放 `C:/xasr-target`

```powershell
cargo build --release
# 产物：C:/xasr-target/release/xasr-cli.exe
```

环境自检：

```powershell
pwsh scripts/setup-env.ps1
```

ONNX Runtime **不下载、不链接**：`ort` 用 `load-dynamic`，运行时加载现有 1.27 DLL：

```
C:/Users/fan/AppData/Local/hermes/hermes-agent/venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll
```

Android（一条命令出 `.so` 并直接落进 jniLibs）：

```powershell
pwsh scripts/build_android.ps1 -Out app/src/main/jniLibs/arm64-v8a
# 产物：dist/android/arm64-v8a/libxasr_jni.so（约 1.6 MB，只支持 arm64-v8a）
```

> Windows 的 NDK 包里 `aarch64-linux-android30-clang` 是无扩展名的 sh 脚本，cargo 直接 exec 会报
> os error 193；脚本统一用 `clang.exe` + `.cargo/config.toml` 里的 `-Clink-arg=--target=…30`。

设备探针（NEON / exp-log 逐位）只能在 aarch64 上编译，需显式开 feature：

```powershell
cargo build --release --target aarch64-linux-android -p xasr-cli `
  --features device-probes --example probe_selftest
```

---

## 用法

```powershell
C:/xasr-target/release/xasr-cli.exe decode `
  --models models/xasr-3840ms-int8 `
  --wav path/to/16k_mono.wav `
  --ort path/to/onnxruntime.dll `
  --threads 6 --tail-pad 2.1 `
  --txt out.txt --srt out.srt
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--threads N` / `auto` | 显式线程数；auto 走设备档位 |
| `--tail-pad 2.1` | 1920ms 模型补尾静音，否则最后约 2s 被吞 |
| `--dump-fbank/--dump-enc/--dump-tokens` | 回归比对用 |
| `--profile prefix` | 仅 `decode`，输出 chrome-trace（需官方全量 ORT .so） |
| `--ep cpu/xnnpack/nnapi/nnapi-nocpu` | 执行后端，默认 CPU |
| `--join-threads N` | joiner 会话线程数，默认 1。离线 decode（先编后解）用 4：decode −44%、e2e −3.9%、逐位一致；**App 的 track 交错路径勿用**（jt4 实测 +10%，jt2 中性） |
| `--abatch` | joiner 自适应批（实验，默认关；jt1 −3.1% decode、jt4 +22%，否决） |
| `--env-pool` | 三会话共用环境全局线程池（实验，默认关；track 实测 +8%，否决） |
| `--pin auto/off/<cpus>` | 大核亲和（Linux/Android）。默认 off；`auto` 把 ORT 工作线程与调用线程钉到大核（见 `xasr_core::device`），打印拓扑与各线程亲和 |
| `--ctx/--lam/--topk` | 上下文 n-gram 联合解码（外部集无收益，默认关） |

整轨字幕（与 App 同语义，含切句与进度回调）：

```powershell
xasr-cli.exe track --models <dir> --wav <wav> --ort <dll> --threads 4 --tail-pad 2.1 --txt out.json
```

> **尾块自动补静音（2026-12-03）**：`build_track_cb` 现在按模型 metadata 的
> `decode_chunk_len` 把尾部补到 chunk 边界，`--tail-pad` 只用来额外加余量。
> 修复前的坑：3840ms chunk 的模型不补尾会**静默吞掉最后 2.47 s 语音**（实测最后一句止于 57.48 s，
> 而不是 60.48 s），CLI 默认 `--tail-pad 0` 会踩到。

### 手机端复现（与 App 同款口径）

框架就是为端侧设计的，跑出 App 那份收益只需要三件事：同一份模型、`--threads auto`、
`--pin auto`（App 的 JNI 默认就是自适应线程 + 大核亲和）。

```bash
# 设备端（aarch64 + ORT 1.27 .so）
./xasr-cli track --models models/xasr-3840ms-int8 --wav 60s.wav \
  --ort ./libonnxruntime.so --threads auto --pin auto --txt out.json
```

M600 Pro（12 核，A55×6 + A75×6）上的参考值，60 s 中文口播：

| 配置 | load | track | rtf |
|---|---:|---:|---:|
| 3840ms + int8（当前生产） | 3.2 s | **7.2~7.4 s** | **0.12** |
| 1920ms + int8（上一版） | 3.2 s | 8.3 s | 0.14 |

差距全部来自 encoder（decode 两版都是 0.75~0.8 s）。若跑出 8 s 以上，先确认三件事：
模型是不是 3840 那份、线程有没有落成 `auto`、设备有没有被别的东西占着（`--threads 4` 在
12 核机上会少用两个大核）。

---

## 模型包

仓库里只留**当前生产模型**一份，且**权重不进 git**：本地目录 `models/xasr-3840ms-int8/`，
分发走 GitHub Release 资产（App 的 `MODEL_URL` 就指向那个 zip）。

| 包 | 用途 | 说明 |
|---|---|---|
| `models/xasr-3840ms-int8` | **生产**：3840ms chunk + 混合精度 + onnxsim | T=397 / decode_chunk_len=384；60s 音频 App 内 track 7.3s、rtf 0.12 |

下载（Release 资产，169,811,057 B，sha256 `0f7c9c45…73edc33`）：

```bash
curl -L -o xasr.zip https://github.com/HagimeLab/X-ASR-model-Reasoning-framework/releases/download/\
model-xasr-zh-en-chunk3840ms-int8mix/xasr-zh-en-zipformer2-chunk3840ms-int8mix-onnxsim.zip
unzip xasr.zip -d models/xasr-3840ms-int8     # 4 个文件直接在根目录
sha256sum -c SHA256SUMS.txt                   # 同一 Release 附逐文件校验
```

Release 页还附 `model_info.txt`，写明相对官方 X-ASR（zh-en / zipformer2）的每一处改动。

历史变体（fp32 基准、1920 base、Swoosh combo、布局链、QGemm）已于 2026-12-03
移出仓库，放在相邻目录 `_xasr_archive_20261203/`；下文实验记录里的 `models_1920*/…`
路径都是那批归档的旧位置，仅作历史标注。

SHA256、挂载要求、失败排查见 [`docs/MODELS.md`](./docs/MODELS.md)；清单脚本：

```powershell
pwsh scripts/models_manifest.ps1            # 生成 docs/models_manifest.json
pwsh scripts/models_manifest.ps1 -Verify    # 校验
```

---

## 部署到 Android App

框架的端侧形态只有三样东西：`libxasr_jni.so`（Rust）+ `libonnxruntime.so`（1.27+）+ 模型目录。
**完整教程见 [`docs/DEPLOY_ANDROID.md`](./docs/DEPLOY_ANDROID.md)**，这里是五步速览：

```powershell
# 1. 编 .so 到 jniLibs（同时把 ORT 1.27 arm64-v8a 的 libonnxruntime.so 放同目录）
pwsh scripts/build_android.ps1 -Out app/src/main/jniLibs/arm64-v8a

# 2. 换包名（JNI 符号硬绑 com.fan.shuatiku；不改包名就跳过，把类放进这个包即可）
pwsh scripts/rename_jni_package.ps1 -Package com.your.app
```

3. 拷 `android/XasrNative.java` 进工程（包名与上一步一致）。
4. 首次启动下载模型 zip，解压到 `files/asr/xasr/`（`encoder.onnx` / `decoder.onnx` / `joiner.onnx` / `tokens.txt`），
   校验 `sha256 0f7c9c45…`。170 MB 不要打进 APK。
5. 调用：

```java
XasrNative.ensureLoaded(ctx);
long h = XasrNative.create(modelDir, ortSoPath, 0 /*线程自适应*/, 8 /*joiner批*/, true /*spin*/);
String json = XasrNative.buildTrackCb(h, pcm16kMono, 18, (done, total) -> !canceled);
// → [{"s":0.3,"e":5.1,"t":"..."}, ...]
```

一次性说清的几个点：

- **`create()` 要 3.2 s 左右**（读 155 MB encoder）。长音频按 10 分钟切段、复用同一个 handle，
  `buildTrack` 每次开头自动 reset，别反复 create/destroy。
- **`threads=0` 是自适应**（在线核数/2，夹在 3..6）；12 核机落 6，8 核机落 4。
- **尾块自动补静音**：`buildTrackCb` 会按 `decode_chunk_len` 对齐长度，不需要调用方补（2026-12-03 起）。
- 常驻内存约 **275 MB**，60 s 中文口播 **7.3 s / rtf 0.12**（M600 Pro 实测）。
- 只支持 **arm64-v8a**；v7a 未验证，别开。
- 实时字幕不可行（160 ms 流式 rtf 2.0），产品形态是整段出字幕。

---

## 验收

四层：L0 构建 → L1 数值回归（逐位/等价）→ L2 精度（≥50 条 CER）→ L3 性能与稳定。
**单条音频逐位通过不算精度证明**；墙钟不能判 <5% 的差异，只认 op 级 profile 节点匹配。

```powershell
pwsh scripts/ci.ps1                         # L0
pwsh scripts/parity.ps1 -Wav <60s.wav> -Models <dir> -Threads 6 -Update
```

完整口径、报告 JSON 格式、设备矩阵见 [`docs/ACCEPTANCE.md`](./docs/ACCEPTANCE.md)。

---

## 目录

```
crates/xasr-kernels/   自定义算子与算子域
crates/xasr-core/      fbank/encoder/transducer/stream/srt/wav/device
crates/xasr-cli/       CLI 与 examples 探针
crates/xasr-jni/       Android JNI（符号硬绑 com.fan.shuatiku.XasrNative，可脚本改）
android/               App 接入用的 Java 桥（XasrNative.java，可直接拷）
tools/                 实验脚本（图手术/量化/评测/画像）
docs/                  EXPERIMENTS / PERF_BOUNDARY / MODELS / DEPLOY_ANDROID / ACCEPTANCE / ROADMAP / RELEASES
scripts/               setup-env / ci / parity / models_manifest / build_android / rename_jni_package
models/                当前生产模型（xasr-3840ms-int8，不进 git，Release 分发）
```

---

## 硬约束（不要改）

1. `pl` 自己维护，每步 += `decode_chunk_len`（16/192）；用 `new_processed_lens` 会让时间轴错位一半。
2. 160ms 模型每 160ms 一次 encoder、每次输出 4 帧（40ms/帧）；时间戳 = 帧号 × 0.04s。
3. 状态张量全零初始化，batch=1；输出 `new_*` 按名字（去掉 `new_`）回填。
4. fbank 边界必须 reflect；预加重必须帧内做。
5. 尾部不足 29 帧的音频直接丢（<0.29s）；在意句尾就补静音帧。

---

## 文档

| 文件 | 内容 |
|---|---|
| [`docs/DEPLOY_ANDROID.md`](./docs/DEPLOY_ANDROID.md) | **部署到 Android App**：编译 .so、打包、模型下发、Java 接入、调参、排错 |
| [`docs/EXPERIMENTS.md`](./docs/EXPERIMENTS.md) | 25 轮实验总账、已证伪路线、七条经验 |
| [`docs/EXPERIMENTS_FULL.md`](./docs/EXPERIMENTS_FULL.md) | 原始全文（含命令、数据、踩坑） |
| [`docs/PERF_BOUNDARY.md`](./docs/PERF_BOUNDARY.md) | 框架层加速空间实测：Rust 胶水占比、Amdahl 上限、与 sherpa 的同构分析 |
| [`docs/MODELS.md`](./docs/MODELS.md) | 包清单、SHA256、算子与挂载要求 |
| [`docs/ACCEPTANCE.md`](./docs/ACCEPTANCE.md) | 四层验收、测量规范、报告格式 |
| [`docs/ROADMAP.md`](./docs/ROADMAP.md) | P0 发版闭环、P1 验收/设备矩阵、决策记录 |
| [`docs/RELEASES.md`](./docs/RELEASES.md) | 发布记录与回滚信息 |

---

## 已知限制

- CLI 只吃 16k 单声道 wav；mp4/m4a 解码在 App 侧（Java）。
- 无 VAD；静音占比低且切段伤精度，已判不做。
- 实时字幕不可行（160ms 流式 RTF 2.02）；产品形态是整段出字幕。
- 精度弱项：快语速喜剧/俚语、纯音乐（域外）。
- 所有性能结论来自一台 M600 Pro；8 核/有 i8mm 机型未验证。

MIT License.
