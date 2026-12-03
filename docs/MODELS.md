# 模型包

本文件回答：**部署要用哪个包、从哪来、怎么校验、加载失败怎么排查。**

模型权重不进 git（`.gitignore` 排除 `models/` 与 `*.onnx`），统一走 GitHub Release 资产，
仓库里只保留清单 `docs/models_manifest.json`。一键获取：

```powershell
pwsh scripts/fetch_model.ps1        # Windows
./scripts/fetch_model.sh            # macOS / Linux
```

默认拉**生产包 combo**。发布页：
[`model-xasr-zh-en-chunk3840ms-int8-combo`](https://github.com/HagimeLab/X-ASR-model-Reasoning-framework/releases/tag/model-xasr-zh-en-chunk3840ms-int8-combo)。
该 Release 有 3 个资产：

| 资产 | 用途 |
|---|---|
| `xasr-zh-en-zipformer2-chunk3840ms-int8-combo-onnxsim.zip` | 四个模型文件 + `model_info.txt`（根目录平铺），128,877,185 B |
| `SHA256SUMS.txt` | 逐文件哈希；`fetch_model` 解压后会拿它再核一遍 |
| `model_info.txt` | 融合口径、图规模与实测差异，口径同本文件 |

不想用脚本时手动来（zip 内文件在根目录）：

```bash
curl -L -o xasr.zip https://github.com/HagimeLab/X-ASR-model-Reasoning-framework/releases/download/\
model-xasr-zh-en-chunk3840ms-int8-combo/xasr-zh-en-zipformer2-chunk3840ms-int8-combo-onnxsim.zip
unzip xasr.zip -d models/xasr-3840ms-int8-combo
# 再按下表核对四个文件的 SHA256（SHA256SUMS.txt 是三列：hash、文件名、字节数）
```

---

## 一、当前生产包：`xasr-3840ms-int8-combo`（Swoosh 融合）

| 项 | 值 |
|---|---|
| 目录 | `models/xasr-3840ms-int8-combo/` |
| 来源 | Release `model-xasr-zh-en-chunk3840ms-int8-combo` 的 zip |
| 压缩包 | `xasr-zh-en-zipformer2-chunk3840ms-int8-combo-onnxsim.zip`，128,877,185 B |
| zip SHA256 | `32557e76cb6fb62783d3217c941749f9361de8f3c479be2cd5fb0609e4847a6e` |
| 模型 | streaming zipformer2（`model_type=zipformer2`），T=397，`decode_chunk_len=384` |
| 精度 | 与基础包同一份权重：MatMul 动态 int8（331×`MatMulInteger` + 308×`DynamicQuantizeLinear`，95 个 MatMul 留 fp32；82 个 Conv 全 fp32） |
| 图规模 | 6,259 → **5,604** 节点；4 个 conv 簇 → `SwooshPre/Post`，57 个 FFN 簇 → `SwooshLFull`，共 65 个 `com.xasr` 节点 |
| 自定义算子 | **需要 `swoosh` feature**（本仓库默认全开）。裁剪内核后加载会报 `not implemented` |
| 权重 | 官方 fp32 微调后导出，dev WER 4.74% |

逐文件校验值（与 Release 的 `SHA256SUMS.txt` 一致）：

| 文件 | 大小 (B) | SHA256 |
|---|---:|---|
| `encoder.onnx` | 155,781,881 | `5c1861111093194ee44a015d2a9821e1e1091aef062b3407b99bf78d99134736` |
| `decoder.onnx` | 11,309,085 | `33769e39310ba38a7e44e72b9ea5a393b855536339c1a56a302a00fc26566a66` |
| `joiner.onnx` | 2,581,488 | `fb22dba57ee6976d421aa893a12d2a5a65b045f3a9cd505978884ea2abc2af6b` |
| `tokens.txt` | 58,806 | `b818a60878b9aae978cbb8ad594acbd403d76d1af2e31ef4197c84e2dbdba27c` |

`decoder` / `joiner` / `tokens` 与基础包逐字节相同，只有 encoder 换成了融合图。

### 性能与一致性

| 平台 | 对比 | encode 相对耗时 | 结论 |
|---|---|---:|---|
| x86 AVX2，6 线程 | combo / base | **0.77~0.79×** | −21~23%；token 序列相同，文本一致或只差标点/近音字，约 6~9% 的 token 时间戳差 1 帧 |
| ARM NEON（M600 Pro / Mate 30 Pro） | combo / base（decode） | **约 0.84× / 0.89×** | M600 Pro 2026-12-03：6.4 vs 7.6 s（−16%，60.9 s 中文中位）；Mate 30 Pro 2026-12-04：1.75 vs 1.97 s（−11%，4 线程）；两机文本逐字相同，track 尾句补齐通过 |

绝对值随 CPU 频率、功耗墙和后台负载一起漂移（同一台机器上两个包会同步快慢，实测见过
combo 663~687 ms，也见过 823~838 ms），对外只报相对值；要绝对值以本机三次中位数为准。

x86 上 `SwooshLFull` 的 exp/log 走 AVX2 向量化（`crates/xasr-kernels/src/swoosh.rs` 的 `vexp8`/`vlog8`）；
CPU 不支持 AVX2/FMA 时退回标量 libm，融合包会比基础包慢，这类机器直接用基础包。
ARM 上走 NEON 路径，常量与 ORT MLAS 同源。

### 复现

融合是纯图手术，不碰权重：把 `experiments/tools/extract_swoosh_full.py` 与
`fuse_swoosh_combo.py` 顶部的 `MODEL` / `CLUSTERS` / `OUT` 三个常量指到基础包 encoder
和临时目录，先导出簇、再融合，产出就是这个 encoder。两份脚本的路径是 1920 时代的硬编码，
改路径即可复用；簇模式必须仍是 57×10 节点 + 4×12 节点，否则说明导出方式变了、不能套用。

### 为什么是 3840 ms chunk

同一份权重、同一个二进制，只把 chunk 从 1920 ms 换成 3840 ms 并补 onnxsim，
60 s 中文口播的整轨耗时从 8.3 s 降到 7.2~7.4 s（M600 Pro，4 线程；`--threads auto` 在 12 核机落 6，同量级）。
精度上没有换模型：两版文本互比 CER 1.67%，encoder 逐位对齐。
代价是最小延迟变大、尾部需要按 `decode_chunk_len` 对齐——`track` 与 JNI 的
`buildTrackCb` 已补到 chunk 边界、再多补一个 chunk 的右上下文（2026-12-03 修正），
CLI 的 `decode` 才需要手动 `--tail-pad`。

---

## 二、基础包：`xasr-3840ms-int8`（无自定义算子）

给两类场景留的退路：自行裁剪内核 / 换其他 ONNX 运行时 / CPU 不支持 AVX2。
发布页：[`model-xasr-zh-en-chunk3840ms-int8mix`](https://github.com/HagimeLab/X-ASR-model-Reasoning-framework/releases/tag/model-xasr-zh-en-chunk3840ms-int8mix)。

| 项 | 值 |
|---|---|
| 压缩包 | `xasr-zh-en-zipformer2-chunk3840ms-int8mix-onnxsim.zip`，169,811,057 B |
| zip SHA256 | `0f7c9c45e5aeb2081718ca650b0cd1f6feae7144c349a829ecdebdb1d73edc33` |
| 图规模 | onnxsim 后 6,259 节点（官方原始图 10,795），体积 593 MB → 155.9 MB |
| 自定义算子 | **无**，任何 ORT 1.27 直接加载 |

| 文件 | 大小 (B) | SHA256 |
|---|---:|---|
| `encoder.onnx` | 155,861,262 | `4afa7efd3cfc550d73db8e3e70821446a1deb037f252dfc936872c912ef02d30` |
| `decoder.onnx` | 11,309,085 | `33769e39310ba38a7e44e72b9ea5a393b855536339c1a56a302a00fc26566a66` |
| `joiner.onnx` | 2,581,488 | `fb22dba57ee6976d421aa893a12d2a5a65b045f3a9cd505978884ea2abc2af6b` |
| `tokens.txt` | 58,806 | `b818a60878b9aae978cbb8ad594acbd403d76d1af2e31ef4197c84e2dbdba27c` |

> 清单不是手写的：跑 `pwsh scripts/models_manifest.ps1` 重新生成，
> `-Verify` 按清单逐文件比对大小与 SHA256，`-Markdown` 打印上表。

---

## 三、目录与命名规则

加载器按固定顺序找文件，**文件名必须精确**：

1. `encoder.onnx` / `decoder.onnx` / `joiner.onnx` / `tokens.txt`
2. 找不到时回退线上命名：`encoder-epoch-99-avg-1.int8.onnx` 那一套

其他要求：

- **单文件自包含**：发布包没有 external data，不需要额外 `.onnx.data`
- **目录可任意放**：CLI 用 `--models`，JNI 用 `create(modelDir, …)` 传绝对路径
- **不要改名解压到子目录**：zip 里 4 个文件在根目录，直接解到模型目录

---

## 四、运行时要求

| 项 | 要求 |
|---|---|
| ONNX Runtime | **1.27.x**（框架按 `ort` 的 `api-27` 编译，`load-dynamic` 运行时加载） |
| 架构 | 64 位；Android 只支持 **arm64-v8a** |
| 内存 | 桌面约 300 MB 峰值；Android 会话常驻约 275 MB |
| 自定义算子域 | combo 包需要 `com.xasr` 的 `swoosh` 算子；基础包不需要 |

ORT 库不随仓库分发。CLI 会依次在 `--ort`、`ORT_DYLIB_PATH`、可执行文件同目录、
模型目录、系统库目录里找；Android 端由 `initOrt()` 从 `jniLibs/arm64-v8a/libonnxruntime.so` 加载。

---

## 五、可选：自定义算子与裁剪

`crates/xasr-kernels` 里的算子由 `experiments/tools/fuse_*.py` 做图手术后挂进 encoder：

| 算子 | feature | 作用 | 用在哪 |
|---|---|---|---|
| `SwooshPre/Post/LFull` | `swoosh` | conv 段与 FFN 的廉价算术融合 | **combo 生产包** |
| `LayoutChain` | `layout` | `Reshape→Transpose` 单趟拷贝 | 实验 |
| `EwChain` | `ewchain` | 元素级链融合（已判死，仅留实验） | 实验 |
| `QGemm` | `qgemm` | 自定义 int8 GEMM（已判死，仅留实验） | 实验 |

默认构建全开。只跑基础包时可以裁到最小：

```powershell
cargo build --release -p xasr-jni --no-default-features
```

> feature 关掉后，加载引用该算子的模型会直接报 `not implemented`。模型与算子必须同版本发布。

---

## 六、失败排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `模型目录缺少 tokens.txt` | 目录不对或没解压 | 用 `scripts/fetch_model.*` 重新获取，`--models` 指向含 4 个文件的目录 |
| `无法加载 ONNX Runtime` | 路径不对 / 版本过低 / 架构不符 | 换 1.27+ 的 64 位库；Windows 是 `.dll`、Linux `.so`、macOS `.dylib` |
| `not implemented` / 找不到 `com.xasr` 算子 | 用了 combo 包但 `swoosh` feature 被裁掉 | 打开 feature 重编；或换基础包 |
| `MatMulInteger [ShapeInferenceError] wrong rank (0)` | 图手术后自定义算子输出形状为空 | 补符号秩 `value_info`（见 `experiments/tools/hint_symbolic.py`） |
| 下载后校验失败 | 半包 / 代理改写 | 删缓存重下；`fetch_model` 会在写盘前比对大小与 SHA256 |
| 首次识别很慢（>10 s / 60 s） | 模型没跑 onnxsim | 用发布包，别跳过 onnxsim 自己重导 |
| combo 比基础包还慢 | CPU 不支持 AVX2，走了标量 exp/log | 用基础包；或在支持 AVX2 的机器上跑 |
| encoder 输出与基线差 0.01 量级 | 图结构变化改变 fp32 累加次序 | 1:1 替换节点，或接受非逐位并跑多语句 CER |
| 换线程数后文本变了 | ORT 输出对线程/缓冲布局敏感 | 固定线程档位再逐位比；跨线程只比 CER |

---

模型如何进 App、怎么发版，见 [`DEPLOY_ANDROID.md`](./DEPLOY_ANDROID.md)；验收口径见 [`ACCEPTANCE.md`](./ACCEPTANCE.md)。
