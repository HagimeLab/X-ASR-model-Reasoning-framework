# 模型包

本文件回答：**部署要用哪个包、从哪来、怎么校验、加载失败怎么排查。**

模型权重不进 git（`.gitignore` 排除 `models/` 与 `*.onnx`），统一走 GitHub Release 资产，
仓库里只保留清单 `docs/models_manifest.json`。一键获取：

```powershell
pwsh scripts/fetch_model.ps1        # Windows
./scripts/fetch_model.sh            # macOS / Linux
```

发布页：[`model-xasr-zh-en-chunk3840ms-int8mix`](https://github.com/HagimeLab/X-ASR-model-Reasoning-framework/releases/tag/model-xasr-zh-en-chunk3840ms-int8mix)。
该 Release 有 3 个资产：

| 资产 | 用途 |
|---|---|
| `xasr-zh-en-zipformer2-chunk3840ms-int8mix-onnxsim.zip` | 四个模型文件（根目录平铺），169,811,057 B |
| `SHA256SUMS.txt` | 逐文件哈希；`fetch_model` 解压后会拿它再核一遍 |
| `model_info.txt` | 相对官方原版的改动说明，口径同本文件 |

不想用脚本时手动来（zip 内 4 个文件在根目录）：

```bash
curl -L -o xasr.zip https://github.com/HagimeLab/X-ASR-model-Reasoning-framework/releases/download/\
model-xasr-zh-en-chunk3840ms-int8mix/xasr-zh-en-zipformer2-chunk3840ms-int8mix-onnxsim.zip
unzip xasr.zip -d models/xasr-3840ms-int8
# 再按下表核对四个文件的 SHA256（SHA256SUMS.txt 是三列：hash、文件名、字节数）
```

---

## 一、当前发布包：`xasr-3840ms-int8`

| 项 | 值 |
|---|---|
| 目录 | `models/xasr-3840ms-int8/` |
| 来源 | Release `model-xasr-zh-en-chunk3840ms-int8mix` 的 zip |
| 压缩包 | `xasr-zh-en-zipformer2-chunk3840ms-int8mix-onnxsim.zip`，169,811,057 B |
| zip SHA256 | `0f7c9c45e5aeb2081718ca650b0cd1f6feae7144c349a829ecdebdb1d73edc33` |
| 模型 | streaming zipformer2（`model_type=zipformer2`），T=397，`decode_chunk_len=384` |
| 精度 | encoder 动态 int8（331×`MatMulInteger` + 308×`DynamicQuantizeLinear`，95 个 MatMul 留 fp32；82 个 Conv 全 fp32） |
| 图规模 | onnxsim 后 6,259 节点（官方原始图 10,795），体积 593 MB → 155.9 MB |
| 权重 | 官方 fp32 微调后导出，dev WER 4.74% |
| 自定义算子 | **无**。整图只用标准 ONNX 算子，任何注册了标准算子的 ORT 1.27 都能直接加载 |

逐文件校验值（与 Release 的 `SHA256SUMS.txt` 一致）：

| 文件 | 大小 (B) | SHA256 |
|---|---:|---|
| `encoder.onnx` | 155,861,262 | `4afa7efd3cfc550d73db8e3e70821446a1deb037f252dfc936872c912ef02d30` |
| `decoder.onnx` | 11,309,085 | `33769e39310ba38a7e44e72b9ea5a393b855536339c1a56a302a00fc26566a66` |
| `joiner.onnx` | 2,581,488 | `fb22dba57ee6976d421aa893a12d2a5a65b045f3a9cd505978884ea2abc2af6b` |
| `tokens.txt` | 58,806 | `b818a60878b9aae978cbb8ad594acbd403d76d1af2e31ef4197c84e2dbdba27c` |

> 清单不是手写的：跑 `pwsh scripts/models_manifest.ps1` 重新生成，
> `-Verify` 按清单逐文件比对大小与 SHA256，`-Markdown` 打印上表。

### 为什么是 3840 ms chunk

同一份权重、同一个二进制，只把 chunk 从 1920 ms 换成 3840 ms 并补 onnxsim，
60 s 中文口播的整轨耗时从 8.3 s 降到 7.2~7.4 s（M600 Pro，4 线程；`--threads auto` 在 12 核机落 6，同量级）。
精度上没有换模型：两版文本互比 CER 1.67%，encoder 逐位对齐。
代价是最小延迟变大、尾部需要按 `decode_chunk_len` 对齐——`track` 与 JNI 的
`buildTrackCb` 已自动补静音，CLI 的 `decode` 才需要手动 `--tail-pad`。

---

## 二、目录与命名规则

加载器按固定顺序找文件，**文件名必须精确**：

1. `encoder.onnx` / `decoder.onnx` / `joiner.onnx` / `tokens.txt`
2. 找不到时回退线上命名：`encoder-epoch-99-avg-1.int8.onnx` 那一套

其他要求：

- **单文件自包含**：发布包没有 external data，不需要额外 `.onnx.data`
- **目录可任意放**：CLI 用 `--models`，JNI 用 `create(modelDir, …)` 传绝对路径
- **不要改名解压到子目录**：zip 里 4 个文件在根目录，直接解到模型目录

---

## 三、运行时要求

| 项 | 要求 |
|---|---|
| ONNX Runtime | **1.27.x**（框架按 `ort` 的 `api-27` 编译，`load-dynamic` 运行时加载） |
| 架构 | 64 位；Android 只支持 **arm64-v8a** |
| 内存 | 桌面约 300 MB 峰值；Android 会话常驻约 275 MB |
| 自定义算子域 | 发布包不需要；自建融合模型才需要 `com.xasr`（见下） |

ORT 库不随仓库分发。CLI 会依次在 `--ort`、`ORT_DYLIB_PATH`、可执行文件同目录、
模型目录、系统库目录里找；Android 端由 `initOrt()` 从 `jniLibs/arm64-v8a/libonnxruntime.so` 加载。

---

## 四、可选：自定义算子（仅自建融合模型需要）

`crates/xasr-kernels` 里的算子由 `experiments/tools/fuse_*.py` 做图手术后挂进 encoder，
属于**实验路线**。发布包不含这些算子；如果你自己跑融合脚本产出新模型，才需要对应的 feature：

| 算子 | feature | 作用 |
|---|---|---|
| `SwooshPre/Post/LFull` | `swoosh` | conv 段与 FFN 的廉价算术融合 |
| `LayoutChain` | `layout` | `Reshape→Transpose` 单趟拷贝 |
| `EwChain` | `ewchain` | 元素级链融合（已判死，仅留实验） |
| `QGemm` | `qgemm` | 自定义 int8 GEMM（已判死，仅留实验） |

默认构建全开。裁剪生产包：

```powershell
cargo build --release -p xasr-jni --no-default-features --features swoosh,layout
```

> feature 关掉后，加载引用该算子的模型会直接报 `not implemented`。模型与算子必须同版本发布。

---

## 五、失败排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `模型目录缺少 tokens.txt` | 目录不对或没解压 | 用 `scripts/fetch_model.*` 重新获取，`--models` 指向含 4 个文件的目录 |
| `无法加载 ONNX Runtime` | 路径不对 / 版本过低 / 架构不符 | 换 1.27+ 的 64 位库；Windows 是 `.dll`、Linux `.so`、macOS `.dylib` |
| `not implemented` / 找不到 `com.xasr` 算子 | 用了融合模型但 feature 没开 | 走 `open_session_tuned` 路径并打开对应 feature；或换回发布包 |
| `MatMulInteger [ShapeInferenceError] wrong rank (0)` | 图手术后自定义算子输出形状为空 | 补符号秩 `value_info`（见 `experiments/tools/hint_symbolic.py`） |
| 下载后校验失败 | 半包 / 代理改写 | 删缓存重下；`fetch_model` 会在写盘前比对大小与 SHA256 |
| 首次识别很慢（>10 s / 60 s） | 模型没跑 onnxsim | 用发布包，别跳过 onnxsim 自己重导 |
| encoder 输出与基线差 0.01 量级 | 图结构变化改变 fp32 累加次序 | 1:1 替换节点，或接受非逐位并跑多语句 CER |
| 换线程数后文本变了 | ORT 输出对线程/缓冲布局敏感 | 固定线程档位再逐位比；跨线程只比 CER |

---

模型如何进 App、怎么发版，见 [`DEPLOY_ANDROID.md`](./DEPLOY_ANDROID.md)；验收口径见 [`ACCEPTANCE.md`](./ACCEPTANCE.md)。
