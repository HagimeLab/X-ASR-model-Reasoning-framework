# X-ASR 手机端 Rust 推理框架（Stage 1：桌面内核）

> **归档说明（2026-11-23）**：本文是重构前的原始实验全文，保留当时的路径、命令与数据，未做改写。
> 其中 `crates/xasr-core/src/{swoosh,layout,ewchain,qgemm}.rs` 已迁到 `crates/xasr-kernels/`；
> 设备探针 example（`probe_selftest` / `probe_logscan`）现在需要
> `--features device-probes`。最新状态与结论见 [`EXPERIMENTS.md`](./EXPERIMENTS.md)。

目标：把 X-ASR（Zipformer-Transducer，5000 词表、带标点）的**整条离线字幕链路**做成一个可移植的 Rust 实现：
视频/音频 → fbank → 流式 encoder → transducer greedy → 字级时间戳 → SRT。

当前阶段只做**桌面 CLI + 正确性对齐**；Android JNI、VAD、大 chunk 导出是后续阶段。

## 已实现

| 模块 | 内容 | 对齐状态 |
|---|---|---|
| `fbank` | kaldi 风格 80 维 log-mel；16k/25ms/10ms、povey^0.85、帧内预加重、去直流、reflect 边界、`snip_edges=false` | **逐位一致**（max_abs = 0.0） |
| `encoder` | zipformer2 流式：`x[1,29,80]` + 115 个状态；`pl` 自维护、每步 += `decode_chunk_len`（16），不用 `new_processed_lens` | **逐位一致**（max_abs = 0.0） |
| `transducer` | stateless decoder（ctx=2）+ joiner + 纯音频 greedy；禁 `<sos/eos>`/`<unk>`；标点/CJK 空格逻辑同参考实现 | **token id 与文本逐条一致** |
| `srt` | 标点优先断句，6s / 22 字兜底，时间轴单调、无重叠 | 新写（参考实现没有时间戳） |
| `wav` | 16k 单声道；float32 / int16 / int24 / int32 | — |

参考 oracle：`tools/oracle.py` 直接调用项目里的 `xasr_joint_decode.py`（`02_方法与脚本/joint_decoder/`）。
对比脚本：`tools/compare.py`；一键跑：`bash tools/parity.sh`。

## 目录

```
Cargo.toml / rust-toolchain.toml / .cargo/config.toml
crates/xasr-core/     fbank / encoder / transducer / srt / wav
crates/xasr-cli/      桌面 CLI（decode 子命令）
tools/oracle.py       Python 参考转储（fbank / enc / token ids）
tools/compare.py      逐位对比
tools/parity.sh       三条 20s 用例的对齐回归
tests/data/           20s 测试切片（外部 easy / 外部 Kali / 训练同域）
```

## 构建（本机现状）

本机没有 MSVC/Windows SDK，`link.exe` 会抓到 Git 的 coreutils。当前用 **GNU 主机工具链 + Strawberry 的 MinGW gcc**：

- `rust-toolchain.toml` → `stable-x86_64-pc-windows-gnu`
- `.cargo/config.toml` → 链接器 `C:\Strawberry\c\bin\x86_64-w64-mingw32-gcc.exe`
- MinGW 的 `ld` **打不开中文路径**，所以构建产物放到 ASCII 目录：`.cargo/config.toml` 的 `build.target-dir = "C:/xasr-target"`

```bash
cargo build --release
# 产物：C:/xasr-target/release/xasr-cli.exe
```

ONNX Runtime 不下载、不链接：用 `ort` 的 `load-dynamic`，运行时加载现有的 1.27 DLL（本机取自 Python 包）：
`C:/Users/fan/AppData/Local/hermes/hermes-agent/venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll`。

## 用法

```bash
C:/xasr-target/release/xasr-cli.exe decode \
  --models "D:/desktop/models/01_模型权重与部署包/基线_线上发布版_epoch99" \
  --wav path/to/16k_mono.wav \
  --ort  path/to/onnxruntime.dll \
  --txt out.txt --srt out.srt
```

可选：`--threads 4`、`--limit-seconds 60`、`--tail-pad 2.1`、`--dump-fbank f.bin`、`--dump-enc f.bin`、`--dump-tokens f.json`、`--quiet`。
用 1920ms 模型时建议加 `--tail-pad 2.1`，否则最后约 2 秒会被大 chunk 吞掉。

1920ms 模型目录：`models_1920/eval_dir/`（encoder/decoder/joiner/tokens 硬链接到下载件）。
模型目录里的文件名既支持 `encoder.onnx` 三件套（微调导出），也支持 `encoder-epoch-99-avg-1.int8.onnx`（线上发布版）。

## 实测（本机 Windows CPU，仅此环境射程）

| 用例 | 音频 | encoder | total | RTF |
|---|---|---|---|---|
| 20s 外部（Python 参考） | 20.0s | 7,113ms | — | 0.356 |
| 20s 外部（Rust） | 20.0s | **4,091ms** | 6,644ms | **0.332** |
| 整片 `BV1oLWx6hEiU` | 559.3s | 115.7s | 124.6s | **0.223** |

- 整片拆分：fbank 0.93s（0.0017）、encode 115.7s（0.207）、decode 5.84s（0.0104）、加载 2.1s。
- Rust 比 Python 参考快约 1.7×，主要来自 Python/ORT 绑定与 numpy 状态搬运的固定开销，**不是内核变快**。
- 同一批 20s 切片上，fbank 与 encoder 输出与 Python 参考 **max_abs = 0.0**（逐位一致），token id 与文本完全相同。

## 1920ms 大 chunk 验证（2026-11-15）

离线字幕不需要低延迟，先验证上游 1920ms 导出是否同权重、精度是否保持、速度能快多少。

**同权重确认**：1920ms 包的 `decoder` 与 `tokens.txt` 的 sha256 与线上 epoch99 **完全一致**；只有 encoder 的导出配置不同：

| 导出 | 文件大小 | T | shift | left-context | 权重 |
|---|---|---|---|---|---|
| 160ms（epoch99 线上版） | 153 MB | 29 | 16 | 96,48,24,12,24,48 | 动态 int8 |
| 1920ms（上游发布版） | 593 MB | 205 | 192 | 256,128,64,32,64,128 | fp32 |

**Rust 框架兼容**：对 1920ms 同样逐位一致（20s Kali：fbank/enc `max_abs = 0`，tokens 99/99）。

**尾部补静音**：大 chunk 每次调用需要 205 帧（2.05s）上下文，原评测每窗只补 0.5s，会吞掉最后约 1.9s，末句被截断。CLI 新增 `--tail-pad`，评测新增 `tools/eval_ext_pad.py`；补 2.1s 后末句完整（"更多的内容咱们就下期再见"）。

**外部 8 条（覆盖率 ≥50%，20,991 字，421 窗，每窗统一补 2.1s）**：

| 模型 | micro CER | S/D/I | 英文命中 | 逐片更好 |
|---|---|---|---|---|
| 160ms（原口径 0.5s 补尾，参考） | 22.51% | 1676/2417/633 | 15.5% | — |
| 160ms（补 2.1s） | 22.07% | 1687/2285/660 | 15.5% | — |
| **1920ms（补 2.1s）** | **21.12%** | 1511/2242/681 | 15.7% | **6/8** |

逐片（160ms → 1920ms）：`BV1EbW36xEHq` 21.99→19.98、`BV12M486YEkg` 26.91→24.72、`BV1ZpWX66EdE` 20.72→19.21、`BV1rpW368ES5` 19.75→18.69、`BV1GoWJ6uEXz` 26.79→26.47、`BV1g2Wo6rEpZ` 45.08→44.81；两条变差的是高覆盖的简单片：`BV1UEnJ6WE5p` 19.39→19.42、`BV1oLWx6hEiU` 8.15→8.31（差异在噪声内）。

**速度（桌面）**：

| 路径 | 160ms | 1920ms | 倍数 |
|---|---|---|---|
| Rust 整片 `BV1oLWx6hEiU`（559s）encode | 115.7s | 18.3s | **6.3×** |
| Rust 整片总耗时 | 124.6s | 32.0s | 3.9× |
| Python 评测 Kali（10.8min 覆盖音频） | 190s | 30s | 6.3× |

原因：调用次数 12× 减少（每次 117 个状态张量）、帧处理比 1.81→1.07；另外这台 x86 上 fp32 比动态 int8 更高效。Rust 与 Python 两条路径给出同样的 6.3×，说明不是语言/绑定差异。

**int8 量化（手机候选）**：用 `tools/quantize_onnx.py` 对 encoder/joiner 做动态 int8（`MatMul + Conv`，与线上 epoch99 同款量化算子：394 个 `DynamicQuantizeLinear` / 344 个 `MatMulInteger` / 82 个 `ConvInteger`）；T/shift/left-context 等 metadata 完整保留。

| 8 条同口径 | CER | S/D/I | 英文命中 | 模型体积 | Rust 整片 559s encode |
|---|---|---|---|---|---|
| 160ms int8（线上） | 22.07% | 1687/2285/660 | 15.5% | 167 MB | 115.7s |
| 1920ms fp32 | 21.12% | 1511/2242/681 | 15.7% | 614 MB | 18.3s |
| **1920ms int8** | **21.06%** | 1501/2257/662 | 16.0% | **167 MB** | 38.7s |

- 量化几乎没有精度代价：净 −0.06pp，逐片差异全在 ±0.52pp 内。
- 在这台 x86 上 int8 比 fp32 **慢 2.1×**（动态 int8 QGEMM 在该 CPU 上不占优）；但同为 int8 时，1920ms 比 160ms 仍快 **3.0×**。ARM 上的相对关系必须真机实测，不能外推。
- Rust 对 int8 1920ms 同样逐位一致（20s Kali：fbank/enc `max_abs=0`，tokens 99/99）。

**结论**：手机候选确定为用户上游基线的 **1920ms int8**（167MB，CER 21.06%，同口径比 160ms 低 1.01pp）。下一步只剩真机 RTF/内存/温升这一道关。

**边界**：本次 1920ms 是**上游基线的导出**，不是本项目 5213 微调权重的导出。若要给微调模型上大 chunk，需要在 Kaggle 用 `export-onnx-streaming.py` 重导（改 `decode-chunk-len` 等参数）。

## 真机测量（2026-11-15，M600 Pro / Android 11）

- 设备：`20210188`（M600 Pro），Android 11，arm64-v8a，12×2.0GHz，16GB RAM。
- 方法：**不用 APK/UI**。Rust CLI 交叉编译到 `aarch64-linux-android`（NDK r28c + clang），与 ORT Android 1.27 `libonnxruntime.so`、int8 1920ms 模型一起推到 `/data/local/tmp/xasr`，`adb shell` 直接运行。
- 线程扫描（60s 片段，encode RTF）：

| 线程 | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| RTF | 0.440 | 0.358 | **0.355** | 0.384 | 0.447 | 0.589 |

  2–3 线程最优；线程越多越慢（模型吃带宽，核间争抢）。

- 整片 `BV1oLWx6hEiU`（559s，3 线程）：load 8.7s / fbank 2.5s / **encode 201.2s（RTF 0.360）** / decode 10.3s / 总 223s（RTF 0.399）；峰值 RSS **367MB**；温度前后读数不变（42.58°C 等），**未见降频**。
- 同机 A/B（60s，3 线程）：160ms int8 encode **83.6s（RTF 1.394）** vs 1920ms int8 **21.3s（RTF 0.355）** → **3.9×**。
- 与桌面 int8 输出对比：token 数相同（2829），文本相似度 **99.92%**（ARM/x86 int8 浮点舍入差异）。
- 结论：10 分钟视频约 **3.6 分钟 encode + 10 秒 decode**，完全离线；启动 8.7s 是每次进程启动的成本，App 内应复用 session。

## 框架对比：Rust 模块 vs sherpa-onnx（同机同模型）

为回答“框架本身有没有更快”，做了一次严格同机 A/B：**同一个 int8 1920ms 模型、同一段 60s 音频、同一台手机、同样补 2.1s 尾部静音**，只换运行时。

- Rust 侧：`xasr-cli`（本仓库），3 线程 / 2 线程
- sherpa 侧：`sherpa-onnx 2.0.1` AAR，最小 APK（`android/sherpa-bench/`，纯 Activity，启动即跑，结果写 logcat），`OnlineRecognizer` + `greedy_search` + `enable_endpoint=false`

| 运行时 | 线程 | 音频 | decode 耗时 | RTF | 峰值 RSS |
|---|---|---|---|---|---|
| **sherpa-onnx 2.0.1** | 2 | 62.1s | 21.65s | **0.349** | 未测 |
| sherpa-onnx 2.0.1 | 3 | 62.1s | 22.79s | 0.367 | 未测 |
| sherpa-onnx 2.0.1 | 4 | 62.1s | 26.23s | 0.422 | 未测 |
| **Rust xasr-cli** | 2 | 60.0s（+2.1s 静音） | 20.45s（encode） | **0.341** | 292 MB |
| Rust xasr-cli | 3 | 60.0s（+2.1s 静音） | 20.62s（encode） | 0.344 | 293 MB |

**结论：两者速度相同（差 ≤2%），框架没有带来加速。** 3.9× 全部来自 160ms → 1920ms 的模型导出变化。

两者输出也一致：同一片段去空白后 325 vs 323 字，相似度 99.4%，差异仅来自空格/标点排版（sherpa 不输出 `▁` 空格）。

**sherpa 的优势**（本次没用到，但它是现成的）：VAD/端点检测、hotwords、beam search、Android AAR 即插即用、token 时间戳。
**Rust 模块的优势**：端到端出 SRT、`--tail-pad` 离线补尾、与参考实现逐位对齐的可验证性、解码逻辑可改。

复现：`bash tools/parity.sh`（对齐）、`android/sherpa-bench/`（`gradle assembleDebug` 后 `adb install`，`am start --ei threads N`）。

## 二次优化（2026-11-15/16）：混合精度 + 上下文联合解码

### 1. 混合精度：int8 只量化 MatMul，Conv 留 fp32 —— 2.0× 提速，内存不变

全 int8（线上 epoch99 的做法）把 `MatMul` 和 `Conv` 都量化成 int8。实测在 ARM 上 **`ConvInteger` 是拖累**：

| encoder 量化 | 体积 | 手机 60s encode | RTF | 峰值 RSS |
|---|---|---|---|---|
| 全 int8（MatMul+Conv） | 153 MB | 20.45s | 0.341 | 293 MB |
| **只量化 MatMul（Conv 留 fp32）** | **155 MB** | **9.31s** | **0.155** | **289 MB** |
| 全 fp32 | 593 MB | 16.70s | 0.278 | 706 MB |

- 混合精度算子构成：`MatMulInteger` 344 + `DynamicQuantizeLinear` 312，`Conv` 82 个保持 fp32。
- **比全 int8 快 2.0×，比全 fp32 也快 1.8×，内存与全 int8 持平**（289 vs 293 MB）。这是本轮最大收益。
- 精度：外部 8 条 CER **21.08%** vs 全 int8 的 21.06%（+0.02pp，噪声级）；整片文本相似度 99.89%。
- 复现：`python tools/quantize_onnx.py <fp32 encoder> <out> --ops MatMul`

**整片 559s（3 线程，混合精度）**：encode 92.6–114.4s（多次运行波动约 20%，设备调度噪声），中位约 **106s（RTF 0.19）**，对比全 int8 的 201s → **约 1.9×**；decode 9.2s；峰值 RSS 358MB；温度无变化。

### 2. 上下文 + 音频联合解码（已实现，但在外部集上无收益）

按需求把「音频分 + 上下文分在 softmax 前联合打分」搬进了 Rust 解码循环：

```
score(k) = log P_am(k | enc[t], hist) + λ · (log P_ctx(k | hist) − base)
```

- 不是首遍识别后重写：逐帧改变 argmax，`hist` 就是已解码 token 序列。
- 上下文模型：token 级 stupid-backoff 3-gram（1808 uni / 24363 bi / 49785 tri），从 pkl 导出成 904KB 二进制（`tools/export_ctx_ngram.py`），二分查找，零额外内存压力。
- **与 Python 参考逐 token 完全一致**（lam=0.05 / 0.15，99/105 tokens 全同）。
- 实测（外部 8 条，int8 1920ms）：lam=0（纯音频）21.06% / 0.05 → 20.70% / 0.15 → 20.68% / 0.30 → 20.72%（3 条子集口径）。**在 8 条全集上 lam=0 是 21.06%、lam=0.05 是 21.08%——净收益为零。**

结论：联合解码已可用（`--ctx model.xng --lam 0.05 --topk 3`），但**外部集数据不支持开启**。原因是训练域 3-gram 只覆盖 5.15h 语料，对自由口播的跨词预测力不足。要它真正起作用需要先补语料重训 n-gram，这是数据问题不是框架问题。

### 3. token 输出速度：批处理 + 跳过无用计算

**joiner 批处理**：一次 ORT 调用算 8 帧 logits，遇非 blank 发射即作废剩余批次重算。60s 片段 decode 1.07s → 1.01s（−6%）。

**跳过 log_softmax（本轮新增，收益更大）**：纯音频路径只需要 argmax，而 log_softmax 是单调变换，**不改变比较结果**。原实现对每帧 5000 维都做 exp+log（14,016 帧 × 5,000 × 2 ≈ **1.4 亿次超越函数**），现在纯音频路径直接在原始 logits 上 argmax；只有上下文路径才计算对数概率。

**特殊 token 过滤**：`Vec::contains` 线性查找（每帧 5000×3 ≈ 2.1 亿次比较）换成构造时建好的 `Vec<bool>` 掩码，O(1)。

实测（60s 片段，3 线程）：decode **1.00s → 0.77s（−23%）**；整片 559s：**9.1s → 7.0s（−23%）**。输出与参考逐 token 完全一致。

### 4. onnxsim 图优化：启动时间 −61%

`onnxsim.simplify(overwrite_input_shapes={'x':[1,205,80]})` 把 encoder 节点从 **12,139 降到 6,249**（约一半，主要是把动态 Shape/Gather/Slice 折叠成常量）。

| 指标 | 优化前 | 优化后 | 变化 |
|---|---|---|---|
| 节点数 | 12,139 | **6,249** | −49% |
| 启动加载 | 9.0–9.3s | **3.5s** | **−61%** |
| 峰值 RSS（60s） | 287 MB | **275 MB** | −12 MB |
| encode（60s） | 9.28–9.30s | 8.89–8.95s | −4%（噪声边缘） |

- **数值不是逐位一致**：encoder 输出 `max_abs = 0.315`（浮点重排导致），但 **CER 完全不变**（4 条 20.11% vs 20.11%，Δ 0.00pp），token 输出相同。
- 因此 `parity.sh` 的「逐位一致」只对未简化模型成立；用简化模型时验收标准是 **CER 与 token 一致**，这一点已在 README 记录。
- 复现：`python -c "import onnx,onnxsim; m=onnx.load(p); s,ok=onnxsim.simplify(m, overwrite_input_shapes={'x':[1,205,80]}); onnx.save(s,out)"`

## VAD 跳静音的实测结论：不建议做（2026-11-16）

原本预期"VAD 省 15–30% 算力"，实测否定。

**① 静音本身很少**（外部 8 条，4326s，30ms 帧 + 相对门限）：

| 视频 | 时长 | 静音占比 |
|---|---|---|
| BV12M486YEkg | 530s | 0.9% |
| BV1ZpWX66EdE | 513s | 1.5% |
| BV1oLWx6hEiU | 559s | 2.1% |
| BV1GoWJ6uEXz | 323s | 4.1% |
| BV1rpW368ES5 | 536s | 6.9% |
| BV1UEnJ6WE5p | 813s | 8.3% |
| BV1EbW36xEHq | 660s | 12.6% |
| BV1g2Wo6rEpZ | 392s | 35.3% |
| **合计** | **4327s** | **8.4%** |

8.4% 静音 × 106s encode ≈ **省 9 秒**。绝大多数是单人连续口播，没有可跳的空白。

**② 切段会显著伤精度**（encoder 状态在段边界重置，丢 left-context）：

| 视频 | 整段 CER | VAD 切段 CER | 代价 | 省下算力 |
|---|---|---|---|---|
| BV1UEnJ6WE5p | 32.84% | 35.00% | **+2.17pp** | 0.4% |
| BV1oLWx6hEiU | 6.25% | 6.68% | +0.44pp | 1.1% |
| BV1g2Wo6rEpZ | 51.66% | 64.91% | **+13.24pp** | 20.5% |

静音越多、切得越碎的片子退化越严重（159 段那条 +13.24pp）。原因是每段重置后，1920ms 模型要重新积累 left-context，而它本来就靠长上下文取胜。

**③ 只切长静音（≥2s）能保精度，但也没得可省**：`BV1g2Wo6rEpZ` 只剩 2 段、省 0.9%、CER −0.13pp（噪声内）；`BV1UEnJ6WE5p` 直接切不出段（0%）。

**结论**：VAD 在这批素材上是**负收益**——要么省不到时间，要么精度掉得比省的时间值钱。已放弃，代码未引入。

**什么情况下才值得重新考虑**：
- 素材是带长停顿的教学/访谈/直播切片（单段静音常 >3s），
- 或者用 VAD 不是为了省算力，而是为了**切字幕行/断句**（那是另一个目的，需要单独验）。

## 端到端验收（2026-11-16，最终配置）

配置：**1920ms 混合精度 + onnxsim**（encoder `MatMul` int8 + `Conv` fp32，6,249 节点，148MB）+ decoder fp32 + joiner int8 + Rust 框架，3 线程，`--tail-pad 2.1`，纯音频 greedy。

### 三轮优化累计

| 轮次 | 改动 | encode | load | decode | RSS |
|---|---|---|---|---|---|
| 基线（160ms 全 int8，线上） | — | 83.6s / 60s | 9.2s | 1.14s | 278 MB |
| 一轮 | 1920ms 大 chunk | 20.5s | 8.6s | 1.07s | 293 MB |
| 二轮 | 混合精度（MatMul int8 + Conv fp32） | 9.3s | 9.2s | 1.00s | 287 MB |
| 三轮 | onnxsim + 跳过 log_softmax + ban 掩码 | **8.9s** | **3.5s** | **0.77s** | **275 MB** |
| **累计** | | **9.4×** | **2.6×** | **1.5×** | +0 MB |

（encode/decode 为 60s 片段口径）

### 精度（外部 11 条 / 25,004 字 / 544 窗）

| 口径 | CER | macro CER | S/D/I | 英文命中 |
|---|---|---|---|---|
| **最终配置** | **27.99%** | 33.76% | 2254/3848/896 | 12.0% |
| 未简化同模型 | 27.99% | 33.76% | 2254/3848/896 | 12.0% |
| 全 int8 1920ms | 29.26% | 34.86% | 2406/4117/793 | 11.9% |
| 160ms int8（线上） | 29.77% | — | 2570/3796/1077 | 13.2% |

覆盖率 ≥50% 的 8 条子集：**21.08%**（全 int8 21.06%，160ms 22.51%）。

### 速度与资源（真机 M600 Pro / Android 11 / 3 线程）

| 指标 | 60s 片段 | 整片 559s |
|---|---|---|
| encode | **8.89–8.95s（RTF 0.149）** | 98.1–109.1s（RTF 0.175–0.195） |
| decode | **0.77s** | **7.0s** |
| fbank | 0.29s | 2.5s |
| 启动加载 | **3.5s** | **3.5s** |
| 峰值 RSS | **275 MB** | **345 MB** |
| 温度/电量 | 42.58°C 稳定 / 100% 未变 | 无变化 |

- **换算**：10 分钟视频 ≈ **1.6 分钟 encode + 7 秒 decode + 3.5 秒启动**。
- 整片首跑偏慢（109s vs 98s）是冷启动与文件缓存，非降频（已核 CPU 频率与温度）。

### 一致性

- 手机与桌面同模型同音频：**输出逐字完全一致（similarity = 1.00000）**。
- 与 Python 参考：未简化模型 fbank/encoder `max_abs = 0`、token 全同；简化模型 encoder `max_abs = 0.315`（浮点重排）但 **CER Δ0.00pp、token 相同**。
- `bash tools/parity.sh` 3 条用例全 PASS。

### 与线上原模型对比

| | 160ms int8（线上） | **1920ms 混合精度+sim（新）** | 变化 |
|---|---|---|---|
| 外部 8 条 CER | 22.51% | **21.08%** | −1.43pp |
| 手机 encode RTF | 1.394 | **0.149** | **9.4×** |
| 启动加载 | 9.2s | **3.5s** | 2.6× |
| 峰值 RSS | 278 MB | 275 MB | −3 MB |
| 模型体积 | 167 MB | 168 MB | +1 MB |

## 2026-11-17 优化：离线整轨 4 线程 + 减少状态搬运

这轮只针对 X-ASR 离线整轨路径，不改模型和 greedy 语义：

- `encoder.rs`：输入特征和 115 个状态张量改用 `TensorRef` 借给 ORT；输出状态原地 `copy_from_slice` 回填，不再每块 clone/新分配整套状态。
- `transducer.rs`：`GreedyState` 的 joiner 改成 8 帧小批量；连续 blank 一次算完，命中非 blank 后作废剩余批次。
- `stream.rs`：`build_track_cb` 直接使用 `feed()` 返回的文本，不再每 130ms 重复算一遍 `current_text()`。
- GIme `TrackBuilder` 离线默认线程数改为 4（按 `availableProcessors()` 封顶；debug 仍可用 `files/asr/.threads` 覆盖）。

真机 M600 Pro / Android 11 / 10 分钟 `test600.pcm`：

| 线程 | 整轨耗时 | RTF |
|---|---:|---:|
| 2 | 116.2s | 0.194 |
| 3 | 105.4s | 0.176 |
| **4** | **95.5 / 99.2 / 96.7s** | **0.159–0.165** |
| 5 | 104.6s | 0.174 |

4 线程中位约 **99s（RTF 0.161）**，比原来的 2 线程 116.2s 快约 **17%**；5 线程开始被带宽/调度反噬。

验证：
- `bash tools/parity.sh` 3/3 PASS：fbank/encoder `max_abs=0.0`，token ids 和文本一致。
- 60s CLI 优化前后输出 sha256 完全一致。
- 10min 输出仍为 156 个原始段 → 139 条 cue，末条 `[595.83–598.80]` 与优化前一致。

排除项：XNNPACK 60s encode RTF 0.210、NNAPI 2.106（CPU 0.145）；`intra_op_spinning` / `parallel_execution` / `memory_pattern` 开关均无收益。4 线程是这台机的离线整轨最优点，正常手机默认按 4 封顶。

## 2026-11-17 3840ms chunk 试验：不切换生产

用 5000 词表 `fintuned_with_punctuation.pt` 同 checkpoint 导出 1920ms/3840ms，3840 用 ORT_EXTENDED 优化（6,115 节点）+ MatMul int8，在 M600 Pro 上实测：

| 路径 | 1920ms | 3840ms | 变化 |
|---|---:|---:|---:|
| CLI 10min 总耗时 | 108.9s | 92.7s | −14.9% |
| CLI 10min encode | 94.5s | 76.3s | −19.2% |
| GIme JNI 10min 总耗时 | 96.7s（最好）/99.2s（中位） | 92.6s | −4.2% / −6.6% |
| JNI 内 rust track | 93.5s | 87.0s | −7.0% |
| 冷加载 | 3.0s | 5.5s | +2.5s |
| 峰值 RSS | 347MB | 356MB | +9MB |

- 3840 的 10min 文本与 1920 相似度 **99.1%**，但开头多出「来说」，少量大小写/标点差异（tokens 3261 vs 3269）。
- 3840 超出该 checkpoint 训练 chunk 范围（训练最大 96），未做外部集 CER 前不能上线。
- App 实际总收益只有 **4–7%**，低于预期的 10–30%；主要被 +2.5s 冷加载和 fbank/decode 固定成本吃掉。
- **结论：生产继续用 1920ms + 4 线程；3840 暂不切换。** 若以后要再试，先做 onnxsim 降低加载，并补外部集 CER。

复现工具：`tools/export_chunk_xasr.py`（本机临时环境需要 k2/torch/onnxscript）。

## GIme 接入（2026-11-16）

### 接入方式

在 GIme 里新增**并列的第二条引擎**，默认关闭、失败自动回退，可随时 A/B：

| 位置 | 内容 |
|---|---|
| `crates/xasr-core/src/stream.rs` | 流式会话：增量 fbank + encoder 状态跨块 + 增量解码 |
| `crates/xasr-jni/src/lib.rs` | JNI 桥（`create` / `feed` / `finish` / `reset` / `destroy`） |
| `GIme/.../XasrNative.java` | Java 侧声明 |
| `GIme/.../AsrEngine.java` | `shouldUseRust` / `startRust` / `feedRust` / `releaseRust` + `selfTest` |

开关：`files/asr/.engine` 写 `rust` 启用（debug 生效），否则走 sherpa。**创建失败自动回退 sherpa，不会白屏。**

### 流式一致性（关键验收）

流式必须与整段批处理输出一致，否则实时字幕和离线 SRT 会对不上。

- `compute_range()` 只计算窗口完整的帧（reflect 只影响真正首尾），内部帧与整段**逐位一致**
- 实测：20s 片段，流式与整段（同为补 2.1s 尾垫）**输出逐字完全相同（identical = True）**

### 同机 A/B（M600 Pro，60s 真实语音，`XASR_SELFTEST` 日志实测）

| 引擎 | encoder 模型 | load | feed（60s） | RTF |
|---|---|---|---|---|
| sherpa | 480ms 全 int8（GIme 原配） | 8.6s | 30.7s | **0.511** |
| sherpa | 480ms 混合精度 | 3.1s | 15.8s | **0.263** |
| **Rust** | **480ms 混合精度** | **3.0s** | **15.2s** | **0.252** |

结论（三条，都是实测）：
1. **提速来自模型，不来自框架**：同模型下 Rust 0.252 vs sherpa 0.263，差 4%（噪声边缘）。
2. **混合精度贡献 1.94×**：0.511 → 0.263。
3. **onnxsim 贡献启动 −64%**：8.6s → 3.0–3.1s。

识别文本两者一致（Rust 输出带空格分隔，sherpa 不带，去空白后同文）。

### 复现

```bash
# 1. 构建 Rust JNI 库并拷进 GIme
cargo build --release --target aarch64-linux-android -p xasr-jni
cp C:/xasr-target/aarch64-linux-android/release/libxasr_jni.so \
   D:/desktop/GIme/app/src/main/jniLibs/arm64-v8a/

# 2. 构建安装 GIme
cd D:/desktop/GIme && ./build.cmd && adb install -r app/build/outputs/apk/debug/app-debug.apk

# 3. 打开开关（debug）
adb shell "run-as com.fan.shuatiku sh -c 'echo rust > files/asr/.engine'"

# 4. 自检（不依赖视频播放/登录）
adb forward tcp:9333 localabstract:webview_devtools_remote_$(adb shell pidof com.fan.shuatiku)
python tools/cdp_eval.py "window.Android.asrSelfTest('rust')"    # 或 'sherpa'
adb logcat -d | grep XASR_SELFTEST
```

## GIme 走「整段出字幕」（选项 C，2026-11-16）

### 为什么不做实时字幕

实测三档 chunk 在 M600 Pro 上的流式 RTF（混合精度 + onnxsim，2–4 线程最优）：

| 导出 | 首字延迟 | 字幕更新 | 手机流式 RTF | 实时可行 |
|---|---|---|---|---|
| 160ms | 0.29s | 0.16s | **2.02** | ❌ 慢 2× |
| 480ms | 0.61s | 0.48s | **1.04** | ❌ 刚过线 |
| 1920ms | 2.05s | 1.92s | 0.19 | ✅ 但延迟 2s |

`RTF > 1` = 解码比音频播放慢，字幕必然越拖越滞后。**X-ASR 0.16B 在这台机上做实时字幕物理上做不到**，所以改走整段：视频先播、字幕后台生成，播完/切集时无缝接上。

### 实现

GIme 本来就有整段字幕链路（`SubsJobService` → `AudioPcm.decode` → `TrackBuilder.build` → `SubsStore`），只换引擎：

| 改动 | 说明 |
|---|---|
| `stream.rs::build_track` | 整段跑完，按满 18 字切句，返回 `(start, end, text)` |
| JNI `buildTrack` | 返回 JSON `[{"s":秒,"e":秒,"t":文本}]` |
| `TrackBuilder.buildWithRust` | 优先走 Rust（1920ms 混合精度），失败回退 sherpa |
| `TrackBuilder` 时间戳 | token 帧号用**绝对帧号**（`frame_base`），修掉缓冲区回收导致的时间回退 |

### 实测（真机，60s 与 7min 视频）

| 指标 | 结果 |
|---|---|
| 60s 音频 | **10.7–13.9s，RTF 0.179–0.231**，16–23 条字幕 |
| 436s 视频 | 154 条字幕，时间跨度 436.1s |
| 时间轴质量 | **0 个非法时间戳、0 个间隙**，平均 15 字/条 |
| 对比原 sherpa+480ms int8 | RTF 0.511 → **0.18**，约 **2.8×** |

### 顺带修掉的一个 bug

原实现字幕换行时调 `reset()`，会清空 encoder 的 115 个状态张量与全部样本，导致每换一行都要重新等一个完整窗口（480ms 模型 0.61s / 1920ms 2.05s）——表现为字幕"一卡一卡"。

新增 `cut()` / `mark_utterance()`：只推进"当前句"起点，保留 encoder/decoder 状态。

### 10 分钟视频实测（2026-11-16，真机 M600 Pro）

用 600.0s / 9,600,000 样本的真实语音，走 GIme 的 `TrackBuilder` 全链路（Rust 引擎，1920ms 混合精度，2 线程）：

| 次 | 耗时 | RTF | 字幕条数 |
|---|---|---|---|
| 1 | 116.8s | 0.195 | 247 |
| 2 | 116.2s | 0.194 | 247 |
| 3 | 121.5s | 0.202 | 247 |
| **中位** | **116.8s（1 分 57 秒）** | **0.195** | 247 |

- 三次波动 ±2.3%，稳定。
- 时间轴完整：末条 `[595.84–598.80]`，覆盖到 598.8s（音频 600s）。
- 字幕密度：247 条 / 600s ≈ 每 2.4 秒一条，平均 15 字。

**结论：10 分钟视频约 2 分钟出完整字幕轨，约为实时的 5 倍速。**

注意：这是**识别环节**的耗时。GIme 的完整链路还包含「下载 mp4」和「解码音频」两步，那两步取决于网速与视频大小，实测中下载 7 分钟视频约 10–20 秒、解码约 2–3 秒。

## 硬约束（不要改）

1. `pl` 自己维护，每步 += 16；`new_processed_lens` 只 +8，用它递推会让时间轴错位一半。
2. 每 160ms 一次 encoder 调用、每次输出 4 帧（40ms/帧），时间戳 = 帧号 × 0.04s。
3. 状态张量全零初始化，batch 维 = 1；输出 `new_*` 按名字（去掉 `new_`）回填。
4. fbank 边界必须 reflect（不重复边缘样本）；预加重必须帧内做。
5. 尾部不足 29 帧的音频直接丢（< 0.29s）；在意句尾就在 `encode()` 末尾补静音帧。

## 已知限制 / 下一步

- 只支持 16k 单声道 wav；mp4/m4a 解码与重采样（symphonia + rubato）尚未接。
- 没有 VAD：整段音频全部送 encoder。下一步接 Silero VAD，跳过静音可省 15–30% 算力。
- 1920ms 已验证并量化：int8 167MB、外部 8 条 CER 21.06%（比 160ms 低 1.01pp）；Rust 桌面 encode 38.7s/559s 音频。下一步是真机 RTF/内存/温升。
- SRT 切句是启发式；字级时间戳目前来自 emission 帧，尚未做 onset/offset 校正。末尾一两个字若在补静音段才吐出，会形成一条很短的单独 cue（文本不丢，后续可并回上一条）。
- 解码旋钮（ctx ngram / λ / blank_bonus）未移植；外部集已证端侧纯音频 greedy 是正确选择。

### 下一步（Stage 2）

1. **Android JNI/APK 接入**：`xasr-android` cdylib（`jni` crate），把 `libonnxruntime.so` + int8 模型放 `jniLibs/assets`，Kotlin 侧传 `ParcelFileDescriptor`，Rust 侧复用 session（避免每次启动 8.7s）。
2. **VAD**：Silero VAD 跳过静音，省 15–30% 算力，同时给 SRT 切句。
3. **媒体解码**：mp4/m4a → symphonia + rubato（或 MediaExtractor/MediaCodec）；当前只吃 16k 单声道 wav。
4. 可选优化：预优化 ONNX 图减少启动时间；3 线程是实测最优点，别默认开满。

---

## 2026-11-19 第四轮：decode 侧微优化落地；流水线与分段并行实测否决

背景：用户反馈整轨字幕仍慢。本轮把剩余优化方向全部做了真机取证，
只采纳有正收益且输出逐位不变的部分。测试期间 GIme App 正在后台批量跑
字幕队列（~4 核占用），干净数据取自交替多轮中的低负载窗口。

### 采纳：D 微优化包（输出逐位一致，已进 GIme jniLibs）

1. **decoder 输出缓存**（`transducer.rs`）：stateless decoder 只依赖最后
   `context_size=2` 个 token，同一 (y1,y2) 的输出恒定。按二元组缓存
   decoder 输出（上限 4096，满则清空），命中即跳过一次推理。
2. **mel 滤波稀疏化**（`fbank.rs`）：三角滤波器支撑连续，预计算每个 bin
   的非零权重区间 `[lo,hi)`，跳过恒零项；f64 累加顺序不变，逐位一致。
   `compute` 与流式 `compute_range` 共用。
3. **joiner/decoder 输入零拷贝 + 缓冲复用**：`TensorRef` 借调用方切片，
   decoder 批复制缓冲 `dec_scratch` 跨批复用；`greedy()` 的 enc 批输入
   直接借 `enc_out` 切片，不再 `to_vec`。
4. **流式 advance() 特征切片借用**：去掉每块一次的 `to_vec` 拷贝。

验证：桌面 60s 外部音频 decode/stream/track 三路径 txt/srt/tokens/JSON
SHA256 与基线完全一致；真机 60s 与 600s track 输出 md5 与基线一致
（600s：`bb683798291d2aee60816c8caa477c89`，155 句）。

真机分量收益（M600 Pro，60s，低负载交替轮）：

| 分量 | 基线 | D 版 |
|---|---|---|
| fbank | 283–320 ms | **70 ms（−75%）** |
| decode | 875–957 ms | 838–897 ms（−5~8%） |
| decode 路径总计 | 15.7–15.9 s | 14.8–15.0 s |

600s 整轨（App ~4 核干扰下，两版同等受影响）：基线 237s vs D 版 206s。
干净整机预期收益按分量折算约 4–5%（fbank ~3s + decode ~1s / 99s）。
**剩余瓶颈仍在 encoder（~93%），框架胶水层已接近榨干。**

### 实测否决：B encode/decode 双线程流水线（已回退，代码未保留）

实现过完整版本：生产线程 fbank+encoder、消费线程解码+切句，有界通道
衔接，进度回调留在 JNI 调用线程；切句时机与串行版逐 feed 对齐，桌面与
真机输出逐位一致，取消语义验证通过。但真机低负载轮整轨反而慢 ~7%
（11.3–11.9s → 12.3–12.4s / 60s）：encoder 的 4 个 intra-op 线程（spin）
与解码线程争内存带宽/抢核，decode 变慢的损失超过重叠收益。与
「模型带宽饥渴、2→4 线程仅 1.17×」的既有结论一致。已回退串行。

### 实测否决：A 分段并行多会话（不采纳）

真机 10min 音频、sim 模型（GIme 后台任务干扰，各配置同等受影响）：

| 配置 | 墙钟 | 单会话 enc RTF |
|---|---|---|
| 单进程 4 线程 | 220 s | 0.330 |
| 2 进程 × 2 线程 | 253 s | 0.384 |
| 2 进程 × 3 线程 | 318 s | 0.487 |

并行会话不增总吞吐（带宽/调度饱和）。另发现：**线程数改变输出文本**
（fp32 Conv 归约序差异 → 临界帧 argmax 翻转），2/3/4 线程三组 md5 互异、
同配置可复现——分段并行还会引入相对 4 线程基线的文本漂移。不做。

### 未做：C 静态 QDQ 量化（待评审）

把 MatMulInteger 动态量化换成校准后的静态 QDQ，省每块激活量化开销，
预期 10–25%。需要校准集 + 外部集 CER 验收，属模型级改动，留待拍板。

### 工程配套

- CLI 新增 `track` 子命令：与 GIme `TrackBuilder.build_track_cb` 同路径
  （含切句/端点/进度回调），用于逐位对照与整轨测速。
- 新 `libxasr_jni.so` 已替换进 `GIme/app/src/main/jniLibs/arm64-v8a/`
  （9 个 JNI 导出符号核验齐全）；旧库备份 `libxasr_jni_prev_20261118.so`，
  源码备份 `crates_backup_20261119.zip`。APK 未重编（避免打断用户队列）。

### 复现

```bash
# 逐位对照（track 路径，与 App 同语义）
xasr-cli track --models models_1920_int8/sim --wav tests/data/ext_easy_60s.wav \
  --ort <libonnxruntime> --threads 4 --tail-pad 2.1 --txt out.json
# 分量耗时
xasr-cli decode --models ... --wav ... --ort ... --threads 4 --tail-pad 2.1 --txt out.txt
```

---

## 2026-11-19 精度验收：4 个新视频，优化零精度损失

素材：B 站热门榜新视频（与既有测试集无重叠），`tools/fetch_bili_eval.py`
抓取音频（playurl fnval=1 → ffmpeg 16k 单声道）。参考字幕接口对新视频
不稳定（空 URL/内容串号），弃用 B 站 AI 字幕，改以**独立云端 ASR 逐字稿**
为参考（analyze_audio，非人工金标准，CER 是系统分歧率/真实错误率上界）。

### 一致性（主结论）

4 个视频、989s 音频，基线与 D 优化版 track 输出 **md5 全部逐位一致**：

| 视频 | 类型 | 时长 | 句数 | base==D |
|---|---|---|---|---|
| BV1JRsw66E1s | 财经讲解·五险一金 | 201s | 41 | ✓ |
| BV1kYsW6NE6E | 音乐向·EUV 光刻机 | 302s | 1（英文歌词片段，域外） | ✓ |
| BV1VBs76qE16 | 口语对话·乐园规则维权 | 358s | 43 | ✓ |
| BV1b2sK6aEJ9 | 喜剧独白·西游脑洞 | 128s | 9 | ✓ |

### 绝对精度（全文归一化 CER，参考=云端转写）

| 视频 | CER | 参考字 | 识别字 | S/D/I |
|---|---|---|---|---|
| 财经讲解 | **12.69%** | 906 | 864 | 57/50/8 |
| 口语对话 | **23.36%** | 916 | 830 | 104/98/12 |
| 喜剧独白 | **41.36%** | 220 | 166 | 33/56/2 |
| **合计 micro** | **20.57%** | 2042 | — | — |

与历史外部集 21.06%（窗对齐口径）量级一致。弱项清晰：快语速喜剧/梗/俚语
错误率高（漏字为主 D=56）；纯音乐视频属域外（输出英文幻觉片段）。
讲解类最稳。评测明细 `tests/acc_20261119/report_cloud.json`，
脚本 `tools/eval_vs_cloud.py`、`tools/eval_track_cer.py`。

---

## 2026-11-19 接入 GIme 并安装验证

1. **APK 内库核对**：`app-debug.apk` 里 `lib/arm64-v8a/libxasr_jni.so`
   = 1482800B，SHA256 前缀 `3ef3e4e9f95fa119`，与 `jniLibs` 源文件一致。
2. **安装**：`adb install -r` 成功；启动后 `files/asr/.engine` = `rust`，
   DeviceProfile 自动取 high 档（4 线程 / batch 8 / spin）。
3. **App 内置整轨自检**（CDP 触发 `Android.asrSelfTestTrack()`，走
   TrackBuilder→buildTrackCb 全链路）：两轮均 `segs=12` 正常返回
   （ms=284889/167502 为与后台队列抢核的数值，无参考意义）。
   注意：logcat 在该设备上抓不到该 App 输出，验证改走
   `window.giAsrStatus` 状态回调经 CDP 读取。
4. **生产队列实测**：安装后队列自动续跑，BV19XaA6jEEF P42 由新库产出
   166 条字幕（0.76–655.44s），时间轴正常、内容连贯；随后 P43 继续运行。
   印证 5 分钟分段断点续认在升级重启后能正确接续。

## 第五轮：App 端定位——瓶颈在模型，不在框架

用户的反馈是「App 里字幕解析还是慢」。这一轮把 App 端 10 倍慢的真实原因查清楚了。

### 现象

清空队列后在 App 内跑整轨自检（`Android.asrSelfTestTrack()`，60s 音频），
三轮串行：`103874ms / 130609ms / 163434ms`，且 seam 只有 12 句，
而 CLI 同一音频约 10–16s、16 句。电池 33.7°C、CPU 满频、档位 high（4 线程/8 batch/spin），
温度与调度都不是原因。

### 逐层隔离（同一 60s 音频、同一台机）

| 组合 | load | track | RTF | 句数 |
|---|---|---|---|---|
| CLI + 优化模型（1920ms 混合精度 + onnxsim），ORT 1.27 | 3.1s | 9.5–15.8s | 0.158 | 16 |
| CLI + App 模型（epoch-99-avg-1.int8），ORT 1.27 | 8.9s | 36.4s | 0.607 | 18 |
| CLI + App 模型，换用 APK 内置 ORT | 8.3s | 46.0s | 0.766 | 18 |
| **App（Rust 路径，App 模型）** | 13.0s | 45.3s | 0.755 | 17 |
| **App（Rust 路径，换成优化模型）** | 5.0s | 11.8s | 0.197 | 16 |

结论：ORT 版本只差 26%，不是主因；**真凶是 App 模型目录里那份 480ms 全 int8 模型**
（`encoder-epoch-99-avg-1.int8.onnx`，153MB），比 `encoder.onnx`（1920ms 混合精度
+ onnxsim，154.6MB）慢约 4×。修法很省事：把 `encoder.onnx / decoder.onnx /
joiner.onnx / tokens.txt` 一并放进 `files/asr/xasr/`（Rust 加载器优先精确名
`encoder.onnx`，sherpa 回退仍用 epoch-99 那套，两者并存互不影响）。

### App 内新旧库对照（同模型、4 线程、fresh 进程）

| 库 | track(60s) 三轮 | 均值 | RTF |
|---|---|---|---|
| 旧库（11-18） | 13283 / 13924 / 12342 ms | 13183ms | 0.206–0.232 |
| 新库（D） | 11712 / 11819 / 11963 / 11885 ms | 11845ms | 0.195–0.199 |

整轨 −10.2%，加上一次加载（约 5.0s）全长 −7.5%；60s 音频从 18.2s 降到 16.8s。
比 CLI 上估的 4–5% 更高，因为 App 是 4 线程 + batch 8 + spin，被优化的解码侧占比更大。

### 排查工具

- 该设备 logcat 抓不到 GIme 任何输出（含 `Log.i`），因此给 `TrackBuilder` 加了
  debug-only 落盘：`files/asr/.track_debug` 记录每次实际走哪个引擎、线程/批/spin、
  加载耗时、track 耗时、句数；回退 sherpa 或 shared 返回 0、异常都会写原因。
- `tools/probe_engine.py`：跑自检时按秒采样 `/proc/<pid>/task/*/comm`，
  用新增线程名判断实际引擎。
- `tools/app_selftest_bench.py`：串行计时（一次触发一条，轮询出现新消息再跑下一条）。
- 注意：App 的 `saveTrack` 里 `MODEL_TAG="xasr-480ms-int8"` 是写死常量，
  **不能**用轨文件里的 `model` 字段判断实际引擎。

### 结论 / 待办

1. 框架侧（D 包）在 App 里稳定贡献 −7~10%，继续抠代码收益已经很薄。
2. App 端最大的空间来自模型：换回 1920ms 混合精度模型，track 45.3s → 11.8s（−74%）。
3. 目前优化模型是手工推进 App 目录的，**重装/换机不保留**。要做成产品级需要：
   把它作为 AsrModels 的一个模型包（或打 progress 里 rename 后清理旧 schema），
   这一步涉及模型下发与 `MODEL_TAG / TRACK_VER` 口径，等确认后再改。

---

## 2026-11-21 第六轮：内核方向系统验证 —— 四条路线全部否决

背景：回答「胶水层榨干后，内核层面还有没有突破」。本轮把剩余四个方向
（静态 QDQ / fp16 / XNNPACK 组合 / ORT 版本升级）全部做真机取证。

**设备/口径**：M600 Pro（ums512，A75+A55），CPU Features 含 `fphp asimdhp asimddp`
（硬件 FP16 算术 + dotprod），**无 i8mm**。电池 23.6°C 起测，全程基线轮稳定
（encode 7.77–7.87s，无降频）。60s `ext_easy_60s.wav`、4 线程、补尾 2.1s、
交替多轮抵消后台负载（`com.freeme.lite.gopush` ~1.3 核）。
基线 = 生产配置（1920ms 动态 int8 MatMul + Conv fp32 + onnxsim，ORT 1.27）。

| 配置 | encode | RTF | 峰值 RSS | load | tokens | 文本相似度 |
|---|---:|---:|---:|---:|---:|---:|
| **基线（动态 int8+sim，ORT 1.27）** | **7.77–7.87s** | **0.129–0.131** | **273–275MB** | **3.5s** | **325** | 1.0 |
| 静态 QDQ v1（83 样本偏域校准） | 9.62–9.76s | 0.160–0.163 | 393–398MB | 4.6–5.4s | 327 | 98.69% |
| 静态 QDQ v2（187 样本四域校准） | 9.59s | 0.160 | 393MB | 5.2s | 328 | 99.09% |
| 全 fp16（CPU EP，io 保持 fp32） | 12.6–14.5s | 0.210–0.241 | 535–644MB | 9.6–10.5s | 324 | 99.34% |
| int8 MatMul + fp16 Conv 混合 | 图非法 | — | — | — | — | — |
| XNNPACK + 全 fp16（1.27 / 1.32） | 19.6 / 19.5s | 0.327 / 0.325 | 720MB | 7.3 / 6.0s | 303 | 严重漂移 |
| XNNPACK + int8 基线（1.32） | 11.8s | 0.197 | 288MB | 3.5s | 325 | — |
| ORT 1.32 + 基线模型 | 7.83–7.84s | 0.130–0.131 | 280MB | 3.2s | 325 | **逐位一致** |

### 1. 静态 QDQ（第四轮遗留的「C 待评审」项）：否决

预期 10–25%（省每块激活量化），实测 **+23% 更慢**，1.27 与 1.32 同样慢。根因：

- **状态边界 Q/DQ**：115 个跨 `run()` 边界的状态张量两侧被插 QuantizeLinear/
  DequantizeLinear，每块做无谓的量化往返（状态本来就是 fp32 进出）。
- **共享权重 fp32 副本**：量化器为未量化消费者保留 fp32 原件，模型 274MB
  vs 生产 155MB（int8 106.8MB + fp32 164.7MB），加载/RSS/带宽全输。
- 正确校准（187 个真实状态样本，讲解/对话/喜剧/安防四域）也救不回速度，
  且 tokens 328 vs 325、相似度 99.09%——精度也不逐位。

**结论：「省激活量化」的预期对有状态流式模型不成立。动态 DQL 从来不是瓶颈。**

### 2. fp16：否决（硬件支持，运行时不接）

芯片有 `asimdhp`，但 ORT 1.27/1.32 CPU EP 的 fp16 内核覆盖不足：
**运行时把 fp16 权重升回 fp32 计算**（RSS 535–644MB ≈ fp32 模型足迹即为证据），
encode +70%，加载 ×3。混合版（int8 MatMul + fp16 Conv）撞 ONNX 类型约束：
`DynamicQuantizeLinear` 只收 fp32（加 op_block_list 可绕），但输出投影
MatMul（未量化）又与 `keep_io_types` 的 fp32 图输出边界冲突——图非法，
且该方向本无预期收益，不再做图手术。

### 3. XNNPACK 组合：否决（复证 11-17，并补测 fp16 组合）

int8 模型 +50% 慢（1.32 上复证）。换全 fp16 模型想借 XNNPACK 原生 fp16 GEMM
→ **2.5× 慢** + tokens 303 严重漂移 + RSS 720MB。算子覆盖不足
（LayerNorm 等回落 CPU），图分割 + 跨 EP Cast 主导，fp16 路径更糟。

### 4. ORT 1.32 vs 1.27：无速度收益

encode ±0.5% 持平，输出**逐位一致**，load −9%（3.2 vs 3.5s），RSS +5MB。
芯片无 i8mm，KleidiAI 的 smmla 新内核用不上，sdot QGEMM 路径与 1.27 相同。
升级不亏（加载略快、输出不变）但**不是提速手段**。

### 总结论

**本机硬件（A75/A55，无 i8mm）+ ORT CPU EP 组合下，内核方向没有可用突破。**
既有 9.4×（大 chunk 导出 + 混合精度 + 图优化）就是这台设备的实际天花板。
剩余理论空间（本轮未做，均为高成本）：

1. **自定义 NEON 内核**（C/asm intrinsics + Rust FFI 替换 ORT 热点算子）——
   这才是「C+Rust 混合」的正确姿势：写内核，不是重写框架。周级工作量，
   对手是 ORT 已优化多年的 sdot QGEMM，预期收益不确定。
2. **换 i8mm 芯片**（A710/X2 及以上）解锁 KleidiAI smmla 内核。
3. **模型级**：更小/蒸馏 encoder；3840ms 大 chunk 已试（App 净收益 4–7%，暂不切换）。

### 工程副产品（可复用）

- `tools/kernel_lab.py`：`simfp32 / calib / qdq / fp16full / fp16mix` 五个子命令；
  校准集 `work_kernel/calib/`（187 个 npz，真实演进状态，四域音频）。
- `tools/bench_ab.sh / bench_ort.sh / bench_xnn.sh`：真机交替 A/B 脚本。
- `work_kernel/models/`：enc_fp32_sim（5045 节点底座）/ enc_qdq（v2）/
  enc_fp16 / enc_mm_fp16（非法图，留作反面样本）。
- 手机：`/data/local/tmp/xasr_{qdq,fp16,mmfp16}/`、`xasr/ort132.so`、`k_*` 输出。
- ORT 1.32 arm64：`C:\xasr-target\ort132\aar\jni\arm64-v8a\libonnxruntime.so`
  （阿里云 Maven 镜像下载；repo1.maven.org 本机 TLS 断流）。

### 踩坑记录

- **ORT C++ shape-inference 写不了中文路径临时文件**（与 MinGW ld 同类）：
  量化临时目录必须 ASCII（本轮用 `D:\xasr-tmp`）；给 `quantize_static` 传
  ModelProto 可绕过文件入口的 shape-infer，但 QDQ 内部临时文件仍要 ASCII。
- fp16 转换：`DynamicQuantizeLinear` 必须进 `op_block_list`；未量化的输出
  投影 MatMul 与 `keep_io_types` 边界冲突无解（除非手工图手术）。
- 校准状态回填要跳过 `new_processed_lens`（int64，不是状态），否则污染 feeds。
- 本机 C 盘长期近满：大模型导出/优化图落盘会瞬间占满并阻塞所有命令通道，
  大文件一律走 D 盘；本轮一次占满后由用户手动删临时文件恢复。

### 复现

```bash
python tools/kernel_lab.py simfp32          # fp32 底座（27s）
python tools/kernel_lab.py calib            # 187 真实状态校准样本
python tools/kernel_lab.py qdq              # 静态 QDQ（TEMP 须 ASCII 路径）
python tools/kernel_lab.py fp16full         # 全 fp16
adb push tools/bench_ort.sh /data/local/tmp/xasr/
adb shell "cd /data/local/tmp/xasr && sh bench_ort.sh 2"
```

---

## 2026-11-21 第七轮：自定义 NEON 内核可行性验证——原型 A/B 与逐算子画像

**问题**：第六轮否决四条现成内核路线后，剩余理论空间是"自定义 NEON 内核（C/asm intrinsics + Rust FFI 替换 ORT 热点算子）"。本轮用微基准 + 逐算子 profiling + roofline 定位真实空间，并做手写 sdot QGEMM 原型 A/B。

**判决（结论先行）**：自定义内核**能试，原型已验证**，但战场不在 GEMM 重写，而在**算子融合**。手写 sdot QGEMM 在 A75 单核达 ORT 单线程的 2×，但系统级仅 ~1.3×（A55 核 GEMM 弱 + ORT 已 4 线程且已融合 DQL）。真正大头是 elementwise 算子汤（真实耗时 ~25%）+ 节点间 dispatch（~12%）= 37%。综合乐观天花板 ~1.3–1.4×（RTF 0.13→0.09–0.10），周级工作量 + 集成风险。**ROI 排序：图级融合/状态布局手术（无需 asm，~10–16%）> 自定义 QGEMM 集成（~15%）> 换 i8mm 芯片/蒸馏。**

### 1. 逐算子画像（ORT 1.32 官方全量 .so，--profile，60s/32 chunks）

生产手机 libonnxruntime.so（1.27，27.9MB）是**精简构建，profiling 输出 0 字节**；换官方 ort132.so 才拿到有效 profile（99.8MB JSON，98720 个 Node 事件 + 66 Session 事件）。profiling 开销 ≈ **每事件固定 ~98µs**（10.4s 额外 / 106k 事件），把 encode 从 7.8s 拉到 18.2s；大 GEMM 节点失真小（~26%），小 elementwise 节点失真大（2–5×），**相对占比可用，绝对耗时须扣开销重建**。

| 算子类 | profiled 占比 | 真实耗时重建 | 真实占比 |
|---|---|---|---|
| GEMM（DQMatMul 25.3% + MMI2F 2.3% + fp32 MatMul 2.9%） | 30.5% | ~115 ms/chunk | **47%** |
| Conv + FusedConv | 8.7% | ~37 ms/chunk | 15% |
| Elementwise（Sub/Add/Where/Mul/Exp/Log/Equal/Sigmoid/Tanh…） | 42.9% | ~60 ms/chunk | **25%** |
| 数据搬运（Transpose/Slice/Concat/Reshape/Split…） | 16.5% | （并入上行） | — |
| 节点间 dispatch/gap | — | ~30 ms/chunk | **12%** |
| I/O binding | — | ~2 ms/chunk | 1% |

重建法：真实 node 时间 ≈ profiled − 事件数×98µs；Session `model_run`≈560ms/chunk（profiled），`SequentialExecutor::Execute`≈557ms，binding 仅 3–5ms。真实 encode 244ms/chunk = GEMM 115 + Conv 37 + elementwise/搬运 60 + dispatch 30 + binding 2。

**关键发现**：ORT 图优化**已把 DynamicQuantizeLinear+MatMulInteger 融合成 DynamicQuantizeMatMul**（287 个/chunk），"融合 DQL 进 GEMM"这个自定义内核卖点 ORT 已经做了。剩余 elementwise 汤才是未融合的大头。

### 2. GEMM 达成率（从 profile 的 input/output_type_shape 精确反推 MAC）

`tools/prof_gemm.py` 用每个事件自带的形状算 MAC = batch×M×K×N，无需猜模型结构：

| 算子 | GMAC/chunk | 达成率（4 线程，profiled） | 节点数/chunk |
|---|---|---|---|
| DynamicQuantizeMatMul | 2.651 | **20.4 GMAC/s**（top 节点 23–25.5） | 287 |
| MatMulIntegerToFloat | 0.302 | 25.9 GMAC/s | 38 |
| fp32 MatMul | 0.054 | 3.71 GMAC/s（小注意力 op） | 95 |
| **GEMM 合计** | **3.007** | **~26 GMAC/s（扣开销后真实）** | 420 |

热点形状全是 **feed_forward3 的批处理小-M GEMM**：`A=[12,1,768] C=[12,1,2560]`（in_proj）、`A=[12,1,2560] C=[12,1,768]`（out_proj），14 层×2 proj；以及 `/out/MatMul` `A=[1,96,2432] C=[1,96,192]`。M=1/12 → **权重流式主导**（B=768×2560≈2MB int8，每 call 必读），不是计算主导。第六轮"缺形状 184+53 节点、MAC 欠计"问题由 profile 自带形状彻底解决：真实 GEMM = 3.0 GMAC/chunk（此前已计 1.49G 仅覆盖 Conv+部分 MatMul）。

### 3. 手写 sdot QGEMM 原型 A/B（examples/neon_gemm.rs）

预打包 B（[N/4][K/4][16] 交织，计时外，对应加载期一次性预打包）+ 4 行×16 列 tile + 16 个 int32x4 累加器 + vdotq_s32（16 MAC/条）+ N 向缓存分块（B panel 驻留 L2，块内复用全部 M tile）+ 尾部融合 requant。含朴素参考抽查（首块+末块边界）。

**踩坑**：① SDOT 按**有符号**解释字节，u8 激活 ≥128 变负 → 真实 u8s8 内核需 +128 零点校正（pack 期预计算 B 列和，每 tile 一次向量加）；探针限幅 A∈0..127 避开。② B 必须打包成 4n×4k 交织，直接对 [N,K] 连续 vld1q 加载的是单 n 的 16 个 k，错。③ 无分块时小-M GEMM 每 4 行块重流 B 全阵，A55 上仅 2.1 GMAC/s；N 分块后升到 3.8。

单核实测（GMAC/s，热点形状）：

| 形状 | A75（cpu7） | A55（cpu0） | ORT 4 线程 |
|---|---|---|---|
| FFN in_proj 12×768×2560 | **11.7** | 3.8 | 23.6 |
| FFN out_proj 12×2560×768 | 11.7 | 3.0 | ~23 |
| out 96×2432×192 | 12.5 | 9.1 | 25.1 |
| mid 24×1920×512 | 12.0 | 5.9 | 25.2 |

**对照结论**：ORT 单线程 ≈ 23.6/4 = 5.9 GMAC/s。手写内核 A75 单核 11.7 = **2× ORT 单线程**；A55 单核 3.8 = 0.64×。现实 4 线程自定义（2×A75+2×A55，与 ORT 调度一致）≈ 2×11.7+2×3.8 = **31 GMAC/s vs ORT 23.6 → 1.3×**。GEMM 占真实 encode 47% → 1.3× on GEMM ≈ **−15% encode**。不是数倍。

**微架构异常（沿用第六轮，搁置）**：纯寄存器驻留 sdot 微基准 A55 29 / A75 14 GMAC/s（与带访存 GEMM 及标准 A55/A75 规格均矛盾）；fmla 全核 7.26。绑核 A/B 已否决（taskset 3f t4 慢 44%，连 fp64 fbank 都慢 2×；默认混合调度最优）。GEMM 带访存实测才是可信度量：A75 强、A55 弱。

### 4. 融合目标（elementwise 25% + dispatch 12% = 37%，真正大头）

profile 节点名定位的具体融合簇：
- **`/activation/` 簇**：Sub×3 + Exp + Log + Mul + Where（~8 个 op 对同一张量反复读写）→ 融合成 1 个 custom op，砍 7 遍访存。最大单簇（Sub 129ms + Exp 41ms + Log 58ms profiled）。
- **`/feed_forward3/out_proj*/`**：Exp + Where 门控。
- **`/conv/conv.*/Log`**：conv 模块激活。
- **115 状态的 Transpose/Concat/Slice**：布局手术，让状态保持注意力期望布局，免每 chunk 转置/拼接（Transpose profiled 742ms，top `/Transpose` 33ms）。

现实融合天花板：elementwise 减半（−30ms/chunk）+ 节点数减少降 dispatch（−9ms/chunk）≈ **−16% encode**。无需 asm，ORT custom op C API（Rust FFI）或图手术即可。

### 5. 综合天花板与 ROI

| 路线 | 预期 encode 收益 | 工作量 | 风险 |
|---|---|---|---|
| 图级融合 + 状态布局手术 | ~10–16% | 中（custom op / onnx 编辑） | 中（精度验收） |
| 自定义 QGEMM 集成（287 节点/chunk） | ~15% | 周级（零点校正+A-pack+多线程+custom op） | 高 |
| 两者叠加（乐观） | **~28%（RTF 0.13→0.094，1.38×）** | 数周 | 高 |
| 更大 chunk 重导出（T=397/shift=384） | ~6–8%（摊薄 dispatch） | 低（需导出管线） | 低 |
| 换 i8mm 芯片 / 模型蒸馏 | 数倍 / 不定 | 硬件 / 训练 | — |

**建议**：既有 9.4× 已是本机硬件 + ORT CPU EP 的现成天花板。自定义内核方向**可行但收益递减**——若追求 ROI，先做图级融合/状态布局手术（无需手写 asm，~10–16%，风险可控）；若坚持内核路线，下一步是 QGEMM 自定义算子集成（ORT custom op C API + Rust FFI，预打包权重 + 零点校正 + 融合 DQL/requant），但预期 ~15% 而非数倍，且须逐节点形状适配 + CER/token 一致性验收。本轮原型已证明手写内核单核能超 ORT 单线程，系统级瓶颈在 A55 核弱 + 融合不足，不在 sdot 吞吐。

### 6. 复现

```
# 逐算子画像（须官方全量 ort132.so，生产精简 .so profiling 无效）
adb shell "cd /data/local/tmp/xasr && LD_LIBRARY_PATH=. ./xasr-cli-prof decode --profile ... "
python tools/prof_sum.py p132.json --chunks 32      # 按 op 聚合占比
python tools/prof_gemm.py p132.json --chunks 32     # 形状反推 GEMM MAC/达成率
# 手写 QGEMM 探针（单核，预打包+N分块）
cargo build --release --target aarch64-linux-android -p xasr-cli --example neon_gemm
adb push .../neon_gemm /data/local/tmp/xasr/
adb shell "cd /data/local/tmp/xasr && taskset 80 ./neon_gemm 12 768 2560 800 256"  # A75
adb shell "cd /data/local/tmp/xasr && taskset 01 ./neon_gemm 12 768 2560 800 128"  # A55
```

**本轮产物**：`tools/prof_sum.py`（修复 list 顶层 JSON）、`tools/prof_gemm.py`（新）、`crates/xasr-cli/examples/neon_gemm.rs`（预打包 sdot QGEMM 探针，N 分块+正确性抽查）、`encoder.rs`/`main.rs` 的 --profile 开关。profile 留存 `C:\xasr-target\calib\p132.json`（99.8MB）。

### 7. 算子融合收益严谨量化（补充，修正第 5 节手估）

第 5 节"融合 ~10–16%"是手估。用 `tools/fusion_savings.py` 逐簇访存模型重算，**实际 ~20–23%（1.25–1.30×），且无需手写 asm**。

**融合对象 = SwooshR/SwooshL 激活簇**。zipformer2 的 Swoosh 激活为数值稳定被导出成 12 个（conv 模块）/ 9 个（FFN）独立 elementwise 节点。以 `/activation/`（SwooshR）为例，输入 x，常量 c0/k1/k0/k4/c5：
```
z = x - c0                                  (Sub)
softplus_stable(z) = max(k1,z) + log(k0 + exp(-|k1-z|))
                                            (Max,Sub_1,Abs,Neg,Exp,Add,Log,Add_1)
out = softplus_stable(z) - k4*x - c5        (Mul,Sub_2,Sub_3)
```
即 `softplus(x-1) - 0.08x + 0.313`（SwooshR）。12 个 op 对**同一张量**反复读写。

**两种收益机制**：
1. **访存**：12 op = 26N passes（10 个 2-pass + 2 个 3-pass），fp32 = 104N 字节；融合成 1 个 custom op = 2N passes（读 x 写 y）= 8N 字节 → **13× 访存减少**。exp/log 计算量不变（floor）。
2. **dispatch**：99 簇 903 节点/chunk → 99 个融合核，消除 804 节点 × ORT 每节点调度开销。

**标定**：`/activation/` N=700416，real 13.55ms/chunk，反推纯访存有效带宽 ~6.3GB/s。逐簇节省 = min(24N×4/BW, real−floor)，floor=0.25ms（exp/log+launch）。

| 簇 | N | op | real ms/chunk | 省 ms |
|---|---|---|---|---|
| /activation | 700416 | 12 | 13.55 | 10.67 |
| /conv/conv.9 | 240768 | 12 | 4.80 | 3.67 |
| /conv/conv.3 | 129920 | 12 | 2.17 | 1.92 |
| /conv/conv.6 | 126048 | 12 | 1.74 | 1.49 |
| /feed_forward3/out_proj | 61440 | 9 | 1.65 | 0.94 |
| /feed_forward1/out_proj | 36864 | 9 | 0.82 | 0.56 |
| …（共 99 簇） | | | | |

**合计**：Swoosh 当前 real 62.9ms/chunk → 访存省 **40.4ms（16.6% encode）** + dispatch 省 804×(9.7–20µs)=7.8–16.1ms → **总 48–56ms/chunk = 19.8–23.2% encode**。**RTF 0.13 → 0.10–0.105，1.25–1.30×**。FFN 小簇张量驻留 cache，节省估算偏保守（融合核实际可能更快）。

**实现路径**：ORT custom op C API（Rust FFI）注册 SwooshR/SwooshL 两个核 + onnx 图手术把 99 簇替换成 custom op。99 簇但仅 2–3 种 pattern（conv 12-op / FFN 9-op），一个核覆盖全部。exp/log 用 NEON 多项式近似（sleef 风格），须验收与 ORT 标量 expf/logf 的数值一致性（CER/token 不变）。

**修正第 5 节 ROI 表**：图级融合收益从 ~10–16% 上修到 **~20–23%**，超过自定义 QGEMM（~15%），成为内核方向 ROI 最高的切入点。叠加 QGEMM 后综合 ~1.4×（RTF→0.09）。

**本轮新增工具**：`tools/fusion_analysis.py`、`tools/fusion_clusters.py`、`tools/fusion_savings.py`。

## 2026-11-21 第八轮：Swoosh 算子融合落地——全融合踩平局帧，B 方案混合融合逐位一致

**问题**：第七轮量化融合 ~20–23% 为内核方向 ROI 最高切入点。本轮把 Swoosh 激活簇真正融合落地（ORT custom op + 图手术），真机 A/B 验收速度与精度。用户指示「精度优先，以不影响精度的最佳方法为主」。

**判决（结论先行）**：
- **全融合（A 方案）已实现并跑通**，Phase 1（4 个干净 conv 簇）encode −6.7%，但**做不到逐位一致**——exp/log 多项式与 ORT MLAS 的亚 ULP 差异会翻转 1 个**数值平局标点帧**（`，`→`。`，token sim 99.692%，词级语义不变）。exp 经实证拟合达 99.79% 逐位（≤1 ULP），log 因 MLAS 结构未知（源码全镜像被墙）停在 85%，无法补齐。
- **B 方案混合融合（用户选定，已落地验收）**：Exp/Add/Log 保留 ORT 原核，仅融合 10 个廉价算术 op 为 `SwooshPre`/`SwooshPost` 两个 custom op。**真机 4 轮 A/B 全部逐位一致（ids_exact=True，sim=100%，text 相同）**，Phase 1 encode **−2.3%**（7726→7552 / 7771→7579ms），且时序极稳（base 受后台噪声飙到 10458ms 时 hybrid 仍 7565ms）。零精度影响，约为全融合增益一半，符合「保精度」预期。

### 1. 全融合实现（A 方案，swoosh.rs SwooshROp）

12 节点 conv SwooshR 簇 → 单 `com.xasr:SwooshR` custom op（单入单出纯 fp32）。NEON 4 宽单 pass，11 个廉价 op 用独立 fp32 向量加减乘严格复刻 ORT 逐 kernel 舍入序；exp/log 用 Taylor 级数 + 区间归约。`ctx.par_for` 复用 ORT 常驻线程池（块 8192，无 spawn 开销）。图手术 `tools/fuse_swoosh.py` 把融合节点插簇首原位保拓扑序，checker 通过。注册 `encoder.rs open_session_tuned` 的 `.with_operators(xasr_op_domain())`（基线不引用该域，无副作用）。

**真机 A/B（6 轮）**：tokens 全 325，encode 最干净轮 7955→7423ms（−6.7%，~14ms/chunk，与访存模型吻合）。**但每轮都有且仅有 1 处 token 差异**：第 84 帧 base=8(`，`) vs fused=9(`。`)，sim=99.692% < 99.9% 验收门。

### 2. 平局帧根因与 exp/log 逆向（实证）

该帧两标点 logit 差≈0，是**数值平局**——任何亚 ULP 偏差都翻转。唯一变量是 exp/log 多项式 vs ORT MLAS。造 Exp/Log 探针模型（`tools/gen_exp_log_probe.py`，N=33004）取 ORT 真值，设备端逐位比对（`examples/exp_log_probe.rs`、`probe_compare.rs`）：

| 实现 | vs ORT Exp 逐位 | vs ORT Log 逐位 |
|---|---|---|
| bionic libm expf/logf | 93.4%（≤1 ULP） | 87.0%（≤3 ULP） |
| 初版 Taylor（7 阶 exp / 5 阶 log） | ~97% | ~84% |
| **minimax 拟合 exp（FMA-Cody-Waite + 6 阶）** | **99.79%（≤1 ULP）** | — |
| log 结构扫描 + 系数 ULP 精修（设备） | — | **85.5%（≤4 ULP，不收敛）** |

**exp 突破**：`tools/fit_exp_log.py` 对 ORT 真值反推多项式目标值，double 最小二乘 + 贪心 ULP 精修，确定 MLAS exp = FMA-Cody-Waite 归约（ln2_hi=0.693145751953125 / ln2_lo=1.4286068203094172e-6）+ 6 阶 minimax Horner-FMA（系数 bits `3efffffb/3e2aaa24/3d2aad8d/3c0931e0/3ab4bf53`）。实现进核后设备验证 99.79% 逐位。

**log 卡点**：`examples/probe_logscan.rs` 设备扫描 18 种结构（倒数 Newton2/vdivq/Newton3 × 组装 FMA/分离/ln2拆分 × log_m 序）+ 系数 ULP 精修，最高 85.5%（vdivq）不收敛。组装序无影响 → 误差不在 e·ln2；MLAS 的 ARM64 log 归约形式与我的 m∈[√0.5,√2)+s=(m-1)/(m+1)+奇次多项式根本不同。**GitHub 及 jsdelivr/gitee/gitcode/ghproxy/gitmirror 全被墙，拿不到 MLAS 源码精确复刻**。故全融合无法逐位一致，平局帧必翻。

### 3. B 方案混合融合（保精度，用户选定）

**原理**：纯算术 op（Sub/Mul/Max/Abs/Neg/Add）逐位精确（独立 fp32 向量 op 无 FMA 收缩，逐节点复刻 ORT）； transcendental（Exp/Log）交给 ORT 原核 → 整图逐位一致。把 12 节点簇拆成 5 节点：

```
SwooshPre(x) → {neg=-|k1-(x-c0)|, max=max(k1,x-c0), mul=x*k4}   (融合 6 op)
Exp(neg) → e          (ORT 原核，保留)
Add(k0, e) → a        (ORT 原核，保留)
Log(a) → l            (ORT 原核，保留)
SwooshPost(max, l, mul) → (max+l)-mul-c5                        (融合 3 op)
```

删 9 个算术节点（Sub/Mul/Max/Sub_1/Abs/Neg/Add_1/Sub_2/Sub_3），保留 Exp/Add/Log，新增 SwooshPre（3 输出）/SwooshPost（3 输入）。**复用原内部张量名**（neg/max/mul/exp/add/log_out）→ 保留节点无需改线。访存 26N→~14N passes（~1.86×），dispatch 12→5 节点。增益约全融合一半，但**保证逐位一致**。

`crates/xasr-core/src/swoosh.rs` 新增 `swoosh_pre/swoosh_post` + `SwooshPreOp/SwooshPostOp`（多输入/输出 custom op，par_for 并行，PreJob/PostJob 整体引用捕获保 Sync）。`tools/fuse_swoosh_hybrid.py` 图手术：4 簇删 36 算术节点 + 8 Pre/Post + 保留 12 Exp/Add/Log，checker 通过，`enc_hybrid.onnx`（154634399B）。

### 4. B 方案真机验收（4 轮交替 A/B，生产 libonnxruntime.so 1.27）

| 轮 | base encode | hybrid encode | 增益 | tokens | 逐位 |
|---|---|---|---|---|---|
| 1 | 7726ms | 7552ms | −2.25% | 325/325 | ✓ sim100% |
| 2 | 7771ms | 7579ms | −2.47% | 325/325 | ✓ sim100% |
| 3 | 10458ms（噪声） | 7565ms | hybrid 稳 | 325/325 | ✓ sim100% |
| 4 | 8104ms | 7780ms | −4.0% | 325/325 | ✓ sim100% |

**4 轮全部 ids_exact=True / sim=100% / text 相同**（`tools/token_ab.py` 比对 dump-tokens）。干净轮（base≈基线 7770）增益 **−2.3%**（~5.6ms/chunk）。hybrid 时序极稳（7552–7780ms），抗后台噪声（round3 base 飙 10458 时 hybrid 仍 7565）——节点数减少降调度抖动是额外收益。RTF enc 0.129→0.126。

### 5. 结论与后续

- **B 方案 Phase 1 已生产就绪**：零精度影响 + ~2.3% encode + 更稳时序。custom op 核心 API 在生产精简 .so（1.27）正常工作。
- **全融合 A 方案保留为可选**：若用户接受 1 个标点级平局帧差异（词级 CER 不变），可换满增益 ~6.7%（Phase1）/ ~20%（全簇）。
- **Phase 2（95 个 FFN/softplus 簇）待做**：38×4 节点 softplus 需 2 输出核、57×10 节点 FFN SwooshL 需 3 输出 + 反量化融合，图手术多输出 rewiring 更复杂。B 方案推广到全簇投影 ~8–12% encode（保精度）；A 方案 ~20–23%。
- **exp/log 逐位匹配 MLAS 仍是开放问题**：exp 已 99.79%，log 需 MLAS 源码（当前网络不可达）或更多结构逆向。若日后取得源码，A 方案可升级逐位一致兼得满增益。

### 6. 复现

```
# 图手术（B 方案混合）
python tools/fuse_swoosh_hybrid.py        # → work_kernel/models/enc_hybrid.onnx
# 构建含 custom op 的 CLI
cargo build --release --target aarch64-linux-android -p xasr-cli --bins
adb push .../xasr-cli /data/local/tmp/xasr/xasr-cli-fused
# 设备建混合模型目录（模型目录是 /data/local/tmp/ 兄弟目录）
adb shell "cd /data/local/tmp && cp -r xasr_sim xasr_hybrid && cp xasr/enc_hybrid.onnx xasr_hybrid/encoder.onnx"
adb shell "cd /data/local/tmp/xasr && sh bench_hybrid.sh libonnxruntime.so 4"
# 逐 token 验收
python tools/token_ab.py hbase_1.json hhyb_1.json ...   # 期望 ids_exact=True sim100%
# exp/log 逆向探针
python tools/gen_exp_log_probe.py
cargo build --release --target aarch64-linux-android -p xasr-cli --features device-probes --example exp_log_probe --example probe_compare --example probe_logscan
python tools/fit_exp_log.py                 # exp minimax 拟合（PC numpy）
```

**本轮产物**：`crates/xasr-core/src/swoosh.rs`（SwooshROp 全融合核 + minimax exp/log + SwooshPreOp/SwooshPostOp 混合核 + neon_exp/neon_log 暴露）、`encoder.rs`（with_operators 注册）、`tools/fuse_swoosh.py`（A 方案图手术）、`tools/fuse_swoosh_hybrid.py`（B 方案图手术）、`tools/gen_exp_log_probe.py`/`fit_exp_log.py`/`token_ab.py`、`tools/bench_fused.sh`/`bench_hybrid.sh`、`crates/xasr-cli/examples/{swoosh_check,exp_log_probe,probe_compare,probe_logscan}.rs`。模型 `work_kernel/models/{enc_fused.onnx,enc_hybrid.onnx,exp_log_probe.onnx}`。设备 `/data/local/tmp/{xasr_fused,xasr_hybrid}`。ORT 真值留存 `C:\xasr-target\calib\out\fused\{ort_yexp,ort_ylog}.bin`。

---

## 第八轮·Phase 2（2026-11-21/22）：FFN SwooshL 全簇混合融合 + 符号秩破解 ORT 形状推断壁垒

### 1. 目标与判决（结论先行）

把 B 方案保精度混合融合从 Phase 1 的 4 个 conv 簇推广到全部 FFN SwooshL 簇。**最终落地：4 conv + 57 个 FFN 簇全融合（含 32 个 value_info 全空的簇，经"符号秩 value_info"破解 ORT 加载期形状推断壁垒），38 个 softplus 簇跳过。真机多轮交替 A/B 全部逐位一致（ids_exact=True / sim=100% / text 相同，tokens 325），干净配对 encode −2.5%~−3.7%，最佳干净轮 7627ms（RTF enc 0.127）。精度零影响。**

| 簇类 | 数量 | 处理 | 原因 |
|---|---|---|---|
| conv SwooshR（12 节点） | 4 | 融合（Phase 1） | 已验收 −2.3% |
| FFN SwooshL（10 节点，value_info 具体） | 25 | 融合 | 10→5 节点含反量化广播，逐位一致 |
| FFN SwooshL（10 节点，value_info 全空） | 32 | **融合（符号秩提示）** | 秩 3 符号维 value_info 破解加载期 rank-0（见 §4） |
| softplus（4 节点） | 38 | 跳过 | 孤立 Sub/Add 夹 3 个 transcendental，B 方案无融合空间 |

### 2. FFN 混合核（含反量化广播融合）

FFN 10 节点簇拓扑（anchor `/feed_forward1/out_proj/Exp`）：`Mul1(scale_in×scale_const)→Mul2(quant_cast×scales)→Add(bias[384]广播)→y`，`Sub(y−c0)→z`、`Mul(y×k4)→mul`、`Exp(z)→Add(+1)→Log→l`、`Sub_1(Where−mul)→Sub_2(−c5)→out`。

B 方案融合廉价算术 op、Exp/Add/Log 留 ORT 原核保逐位：
- `SwooshPreFfn`（3 入 quant_cast/scale_in/bias，2 出 z/mul）：`sm=scale_in[0]×scale_const`；逐元素 `mm=quant×sm; y=bias[(offset+i)%C]+mm; z=y−c0; mul=y×k4`。**全分离 fp32 op、无 FMA 收缩**，与 ORT 反量化+广播加法逐位一致。attrs scale_const/c0/k4。
- `SwooshPostFfn`（2 入 Where/mul，1 出 out）：`out=(Where−mul)−c5`。attr c5。
- 中间 Exp/Add/Log 复用原张量名免改线。10 节点→5 节点（PreFfn+Exp+Add+Log+PostFfn）。

`swoosh.rs` 新增 `swoosh_pre_ffn/swoosh_post_ffn` + `SwooshPreFfnOp/SwooshPostFfnOp` + `PreFfnJob/PostFfnJob`（par_for 整体引用捕获保 Sync），注册进 `xasr_op_domain()`（现 5 op）。`tools/fuse_swoosh_phase2.py` 从原始 encoder 同时融合 conv+FFN，PreFfn 插 Exp 正前方（`idx_of[exp_n]`，避免簇首插入致 quant_cast 输入拓扑错），PostFfn 插 Sub_1 处。全簇删 435 算术节点 + 122 Pre/Post + 保留 183 Exp/Add/Log。

### 3. 真机验收（交替 A/B，生产 libonnxruntime.so 1.27，4 线程 --tail-pad 2.1）

全融合模型多轮逐位验收：**所有轮 ids_exact=True / sim=100% / text 相同 / tokens 325**（`tools/token_ab.py` 比对 dump-tokens，含规范模型复验）。时序干净配对：

| 轮 | base encode | hybrid2 encode | 增益 | 逐位 |
|---|---|---|---|---|
| 干净配对 1 | 7945ms | 7749ms | −2.47% | ✓ sim100% |
| 干净配对 6 | 8605ms | 8287ms | −3.70% | ✓ sim100% |
| 最佳干净单轮 | — | 7627ms | RTF 0.127 | ✓ sim100% |

干净配对增益 **−2.5%~−3.7%**，优于部分融合（25 簇 −1.7%）。本会话后台噪声重（com.freeme.lite.gopush ~1.3 核，base 多轮飙 10600），取双方均干净的配对；hybrid2 最佳 7627ms 低于基线凉机 7770ms。RSS 276MB（+2MB custom op 库开销）。增益量级受限于 FFN 簇张量小（N=36864–61440 vs conv 129920–700416）。

### 4. 关键发现与突破：ORT 加载期形状推断壁垒 + 符号秩解法

**现象**：融合全部 57 FFN 簇时，ORT 加载报 `MatMulInteger [ShapeInferenceError] Input tensors of wrong rank (0)`（下游 DynamicQuantizeLinear 见 custom op 输出 rank-0）。Phase 1 conv 输出喂 Conv（容忍）未触发；FFN 输出喂 DQL→MatMulInteger（严格 rank 校验）才暴露。

**根因链**（深度拆解）：
1. ORT 加载期跑形状推断，custom op（com.xasr 域）输出形状**只能靠 `infer_shape` 回调读输入形状透传**，graph 里预存的 value_info 会被回调结果覆盖。
2. `SwooshPreFfn.infer_shape` 设输出=input[0]（quant_cast）形状；`SwooshPostFfn` 设输出=input[0]（Where）形状。若输入形状在加载期为空（秩 0），输出即空→覆盖具体 value_info→下游 DQL/MatMulInteger rank-0 崩。
3. 原始模型 6748 条 value_info 中 **3791 条空 dims**（流式编码器形状依赖运行时 processed_lens + U-Net 上采样 skip-connection Concat，onnxsim/ONNX infer_shapes 即便加载外部权重、钉 batch N=1 也推不出）。其中 32 个 FFN 簇**整片局部张量全空**。
4. **弯路**：补"具体维"value_info（按簇 bias 维 C + 阶段 T 赋 [T,1,C]）会让具体提示与符号邻居在簇边界残差 Add 处冲突（`Add Incompatible dimensions`），且 in_proj MatMulInteger 输入 A 维=Cin≠C 易误设——打地鼠不可收敛。根因：空簇形状本就**动态依赖 processed_lens**，钉具体维既错误又冲突。

**编码器结构发现**（U-Net 式）：E0–E3 下采样 T=96/48/24/12、C 递增（384→1920）；E4/E5 上采样镜像 T=24/48、C 递减（E4 的 C{1152,1920} 仅在 T=24，E5 的 C{576,960} 仅在 T=48，由具体形状全集验证）。32 空簇正是 E3 宽层（C=2048/2560）+ E4/E5 全部上采样层。

**突破解法（符号秩 value_info）**：ORT 报错是 **rank-0（秩未知）而非维值**。给空簇局部链张量补**秩 3、各维独立符号名**的 value_info（`[f'{name}#0', 1, f'{name}#2']`，batch 维=1，保留原 elem 类型）：
- custom op `infer_shape` 读到输入秩 3→透传输出秩 3→DQL/MatMulInteger **秩校验通过**。
- 各维独立符号名避免假相等约束；符号维的广播/ matmul 维值兼容性**延迟到运行时**判定→不在加载期与符号邻居冲突。
- 覆盖范围：簇内全部节点 in/out + ext_in/out + quant_cast 的 Cast 输入（in_proj MatMulInteger 输出）+ Where 生产者输入（Equal/z/l）+ final 下游 DQL 输出（仅 DQL，不碰残差 Add）。`_scale`/`_zero_point` 设标量。共 580 条。

`fuse_swoosh_phase2.py` 默认全融合 + 自动对空簇（`final_concrete(c)` 判否）补符号秩；`--partial` 回退旧 25 簇保守版。**真机验证：全 57 簇加载成功、逐位一致、encode 7627–7843ms。**

### 5. 结论与后续

- **Phase 2 全融合生产就绪**：零精度影响 + ~2.5–3.7% encode（干净配对），全部可融合簇（4 conv + 57 FFN）完成。符号秩 value_info 是 ORT custom op 在动态形状图里的通用加载期形状推断解法。
- **softplus 38 簇**：B 方案无融合空间（孤立 Sub/Add），A 方案需逐位 log（待 MLAS 源码）。
- **A 方案满增益仍待 MLAS log 源码**（网络不可达），B 方案不受影响。
- **进一步增益方向**：FFN 簇张量小、增益有限；更大收益在 conv/attention 大算子或 A 方案全融合（~20%，需 exp/log 逐位）。

### 6. 复现

```
python tools/fuse_swoosh_phase2.py          # 默认全融合 → work_kernel/models/enc_hybrid2.onnx（4conv+57FFN+符号秩）
# python tools/fuse_swoosh_phase2.py --partial   # 旧 25 簇保守版 → enc_hybrid2_partial.onnx
cargo build --release --target aarch64-linux-android -p xasr-cli --bins   # 5 op
adb push .../xasr-cli /data/local/tmp/xasr/xasr-cli-fused && adb shell chmod 755 ...
adb shell "cd /data/local/tmp && cp -r xasr_sim xasr_hybrid2 && cp xasr/enc_hybrid2.onnx xasr_hybrid2/encoder.onnx"
adb shell "cd /data/local/tmp/xasr && sh bench_hybrid2.sh libonnxruntime.so 6"
python tools/token_ab.py base_1.json h2hyb_1.json ...   # 期望 ids_exact=True sim100%
```

**本轮产物**：`swoosh.rs`（+swoosh_pre_ffn/post_ffn + SwooshPreFfnOp/SwooshPostFfnOp + PreFfnJob/PostFfnJob，5 op）、`tools/fuse_swoosh_phase2.py`（conv+FFN 全簇图手术 + 空簇符号秩 value_info，--partial 回退）、`tools/hint_symbolic.py`（符号秩提示独立脚本）、`tools/bench_hybrid2.sh`、模型 `work_kernel/models/enc_hybrid2.onnx`（154650011B，全融合规范版）、设备 `/data/local/tmp/xasr_hybrid2`。验收 dump `C:\xasr-target\calib\out\fused\{canon,sym,symhyb_1..4,h2base_*,h2hyb_*}.json`。

### 第八轮续 · A 方案全融合（SwooshR conv + SwooshLFull FFN 单 pass）形状壁垒验证（2026-11-22）

**结论先行**：符号秩 value_info 同样破解 A 方案全融合的形状壁垒——`SwooshLFull` 单 pass 核（吸收 FFN 10 节点簇 + Where/Equal，custom vexpq/vlogq）全 57 簇 + 4 conv SwooshR **加载成功**，干净配对 encode **−12~14%**（最佳 6903ms / RTF 0.115），本 60s 输入 7 轮全逐位。**但精度非通用保证**：conv-only A 方案同二进制仍 FAIL（frame 84 平局帧），afull 逐位是 custom 核微扰对本输入恰好抵消的巧合，须多语句 CER 验证后方可谈生产。

**验证目标**：B 方案靠符号秩过形状壁垒后，追问 A 方案单 pass 核（含 custom exp/log）能否同样绕过。答：能。`SwooshLFullOp.infer_shape` 读输入秩透传，符号秩提示使空簇局部链秩 3 → 下游 DQL/MatMulInteger 秩校验过；Where/Equal 被吸收删除，无额外空形状边界。

**判决表**（M600 Pro，4 线程，ext_easy_60s，交替 A/B）：

| 方案 | 加载 | 干净 encode | 增益 | 本输入精度 |
|---|---|---|---|---|
| 基线 xasr_sim | ✓ | ~7770–8323ms（噪声轮 10143–10598） | — | tokens 325 |
| A conv-only（xasr_fused） | ✓ | — | — | **FAIL** sim99.692%（frame84 base8/fused9） |
| A 全融合（xasr_afull） | ✓ | 6903–7339ms | 相邻配对 −14.4%/−14.1% | 7 轮 ids_exact=True sim100% |

**精度 nuance（关键，精度优先须正视）**：conv SwooshR 核在 conv-only 与 afull 中完全相同，conv-only FAIL 证明 custom exp/log 确实引入亚 ULP 微扰并翻转平局帧。afull 之所以逐位，是 FFN SwooshLFull 的 custom log 微扰在 frame 84 处恰好把 logits 推回基线 argmax（扰动抵消巧合），且 FFN 输出经 DQL int8 量化掩蔽了大部分 log ULP 差。**这不是通用逐位保证**——换输入/换线程数，custom log 的 ULP 差可能在其他平局帧翻转。afull 的 ~12% 速度诱人，但按精度优先标准，须跑多语句 CER（≥数十条不同音频）确认无漂移，才能与 B 方案（ORT Exp/Add/Log 逐位、通用安全）并列生产候选。

**复现**：
```
python tools/fuse_swoosh_l_full.py     # 4 SwooshR + 57 SwooshLFull + 192 符号秩 → enc_afull.onnx
cargo build --release --target aarch64-linux-android -p xasr-cli --bins   # 6 op
adb push enc_afull.onnx → /data/local/tmp/xasr_afull/encoder.onnx
adb shell "cd /data/local/tmp/xasr && sh bench_afull.sh libonnxruntime.so 4"
python tools/token_ab.py base_1.json k_aafull_1.json   # 本输入 ids_exact=True；conv-only 对照 FAIL
```

**本轮产物**：`swoosh.rs`（+swoosh_l_full/SwooshLFullOp/LFullJob，6 op）、`tools/fuse_swoosh_l_full.py`（A 全融合图手术 + 符号秩）、`tools/bench_afull.sh`、模型 `work_kernel/models/enc_afull.onnx`（154555496B）、设备 `/data/local/tmp/xasr_afull`。dump `C:\xasr-target\calib\out\fused\{afull,k_afull_2/3,k_convonly,k_aafull_1..4}.json`。

**路线建议**：B 方案（enc_hybrid2）已是通用逐位生产就绪（~3%）。A 方案（enc_afull）形状壁垒已破、~12% 速度但精度待多语句验证——若 CER 验证通过则 A 方案取代 B 方案（更大增益）；若漂移则回 B 方案，或攻 MLAS log 逐位（网络不可达，开放）。

### 第八轮续 2 · A 方案多输入精度判决 + MLAS log 逐位攻击受阻（2026-11-22）

**结论先行**：A 方案（afull）**多输入精度不稳定，按精度优先否决生产**；B 方案（enc_hybrid2）维持唯一生产候选。MLAS log 逐位攻击因源码不可达 + 二进制 stripped + 离线拟合卡 88% 而**未能解锁**，A 的 ~12% 增益在保精度前提下不可取。

**多输入稳定性验收**（base=xasr_sim vs afull=xasr_afull，4 线程，7 条输入：3 真实 + 4 变体）：

| 输入 | tokens base/afull | ids_exact | sim | 判决 |
|---|---|---|---|---|
| ext_kali(20s) | 106/106 | True | 100% | PASS |
| v3_60 | 292/292 | True | 100% | PASS |
| v4_60 | 64/63 | False | **96.063%** | **FAIL**（@2 base8→fused18，内容 token 差） |
| e_crop10_40 | 163/163 | True | 100% | PASS |
| e_crop20_60 | 221/221 | True | 100% | PASS |
| e_noise | 326/325 | False | 99.539% | FAIL（@19 标点平局） |
| e_gain05 | 328/328 | True | 100% | PASS |

v4_60 的 sim96% 是**内容 token 实差**（非仅标点平局），证明 afull 的 custom exp/log 微扰在其它输入上真实翻转 argmax。ext_easy_60s 的 7 轮逐位确为微扰抵消巧合。**A 方案不满足"通用逐位/CER 不变"验收，否决。**

**MLAS log 逐位攻击（受阻，记录死路）**：
- 网络：Clash 已开（mixed-port 40858，控制器 9097），google/microsoft-terminal raw 通，但 **microsoft/onnxruntime 特异性不可达**——raw/github.com/codeload 全 404（多分支多 tag）、api.github.com 两 IP 均 403 限流、gitee mirrors 空仓库。非全局墙，是该仓库经此通道不可达。
- 二进制：设备 libonnxruntime.so（27985944B）**全 stripped**（defined 符号 1 个），无法按符号定位 MLAS log NEON 核。
- 离线逆向：以真值 ort_ylog.bin + 探针输入 lx=Abs(xs)+1e-4，用 FMA 语义复现 cephes/Eigen plog 候选，最佳 **88.4% 逐位（max 2ULP）**——确认 ORT log 属 cephes 族但精确 op 序/系数需源码，离线拟合不收敛到 100%（与早前设备扫 85.5% 同族同壁垒）。
- 结论：无 MLAS/Eigen log 精确源码则 vlogq 无法逐位，conv SwooshR 微扰无法消除，A 方案保精度不可达。

**最终路线**：**B 方案 enc_hybrid2 为生产唯一选择**（通用逐位、~3%、符号秩全融合）。A 方案 enc_afull 留作实验（~12% 但精度不稳），除非日后取得 MLAS log 源码实现逐位。

**本轮产物**：`tools/fit_log_offline.py`（cephes 离线拟合）、`tools/make_variants.py`（变体生成）、`tools/bench_afull_multi.sh`（多输入验收）、变体 wav（e_crop10_40/e_crop20_60/e_noise/e_gain05/v3_60/v4_60）、dump `C:\xasr-target\calib\out\fused\m_{b,a}_*.json`、`D:\xasr-build\libonnxruntime_dev.so`（stripped 副本）。

### 第九轮 · ORT 内核逐位攻克（源码取回 + 参数序 bug + 有理逼近）（2026-11-22）

**结论先行**：**Exp 与 Log 双双打到 33004/33004 = 100% 逐位一致（max_ulp=0）**；A 方案 **conv-only（enc_fused）随之 100% 逐位 PASS**（旧 frame84 平局消失），冷机配对约 −3.8%。但 **A 全融合（enc_afull）仍不可用**：其 encoder 输出与 base 仅 21.9% 逐位、mean_abs 0.0106（57 FFN 单 pass 融合的累加次序漂移，非 exp/log 可修），v4_60 仍 FAIL、e_noise 已转 PASS。

**源码链路**（原仓库不可达的绕行，已闭环）：
- ORT 1.27.0：gitcode 镜像 `gh_mirrors/on/onnxruntime` → `D:\xasr-build\ort_repo`（VERSION_NUMBER=1.27.0）。
- Eigen：gitlab `libeigen/eigen` 3.4.0 tag + **按 `cmake/deps.txt` 精确拉取 commit `1d8b82b`**（`gpmf_ort.h`）。用户自下的 `onnxruntime-master` 与 `raymondxyang` fork 均为 0.3.0，无 `MlasComputeExp`，无用。

**两个真 bug（已修）**：
1. **`vfmaq_f32` 参数序**：本 build 语义为 `vfmaq_f32(a,b,c)=a+b*c`（累加器在前；Eigen `pmadd(a,b,c)=vfmaq_f32(c,a,b)` 印证）。此前按 `a*b+c` 传参导致 Exp/Log 双双 0%、数量级错。改正后向量与标量逐位相等。
2. **Log 算法版本错**：ORT 钉的 Eigen commit 把 3.4.0 tag 的 9 项 cephes 多项式**换成有理逼近 `r(x)=p(x)/q(x)`**（alpha 3 项 / beta 4 项），且 Horner 被编译期 FMA 收缩。按此复刻即 100%。

**逐位验收（设备 probe_compare，真值 ort_yexp/ort_ylog）**：

| 内核 | 算法来源 | bit_exact | max_ulp |
|---|---|---|---|
| Exp | MLAS MlasComputeExpVector（XNNPACK 常量） | **33004/33004 (100%)** | 0 |
| Log | Eigen 1d8b82b plog_impl_float 有理逼近 + FMA Horner | **33004/33004 (100%)** | 0 |

**A 方案判决（新核重验）**：

| 验证 | 结果 | 判决 |
|---|---|---|
| conv-only（enc_fused, ext_easy_60s） | 325/325 ids_exact=True sim=100% | **PASS（逐位）** |
| conv-only 计时（4 轮交替，冷机首对） | base 8223ms → fused 7910ms | **约 −3.8%**（后段 base 升至 ~10900ms 为热降频，不可用） |
| afull e_noise | 326/326 ids_exact=True sim=100% | **PASS（原 FAIL 已救回）** |
| afull v4_60 | 64/63 ids_exact=False sim=96.063% @2 | **仍 FAIL** |
| afull encoder 输出 vs base | 21.9% 逐位、mean_abs=0.0106、max=0.525 | 融合累加次序漂移 |

**判读**：exp/log 逐位只解决了 SwooshR 激活侧微扰；afull 的剩余漂移来自 **57 FFN 全融合单 pass 的浮点累加次序**（与 B 方案在 matmul 边界切两刀的 Pre/Post 结构不同），属结构性问题、不是 ULP 问题，保精度不可达。**生产仍以 B 方案 enc_hybrid2 为准**；A 的 conv-only 已逐位、可作增量（若 B 未含 conv 融合则叠加，约 3–4%）。

**产物**：`crates/xasr-core/src/swoosh.rs`（新 vexpq/vlogq + expq_scalar/logq_scalar，含 `exp_vec_lane0`/`log_vec_lane0` 自检接口）、`crates/xasr-cli/examples/probe_selftest.rs`（向量/标量逐位自检）、`tools/which_log.py`、`tools/log_variants.py`、`tools/log_rat.py`、`tools/log_rat_sweep.py`（真值反推实现）、`tools/cmp_enc.py`、`D:\xasr-build\gpmf_ort.h`（ORT 钉 commit 的 Eigen 文件）、`D:\xasr-build\eigen34`（含 FETCH_HEAD=1d8b82b）。

### 第九轮续 · 漂移源定位：conv SwooshR，SwooshLFull 完全逐位（2026-11-22）

**结论先行**：把 A 全融合拆开验证后确认——**唯一漂移源是 4 个 conv 的 SwooshR 全融合**；**57 个 FFN 的 SwooshLFull 单 pass 与 ORT 逐位相同**。据此新增模型 `enc_lfull`（只做 FFN 单 pass、conv 保持原样）：**encoder 786435/786435 = 100% 逐位（max_abs=0），8 条输入 token 全 PASS**。

**拆解证据（同一 v4_60，encoder 3145740B = 786435 f32）**：

| 模型 | com.xasr | Exp/Log | encoder vs base 逐位 | mean_abs | max_abs |
|---|---|---|---|---|---|
| conv-only（enc_fused） | SwooshR×4 | 95/95 | **21.88%** | 0.01059 | 0.5254 |
| afull（enc_afull） | SwooshR×4 + SwooshLFull×57 | 38/38 | **21.88%** | 0.01059 | 0.5254 |
| 叠加（SwooshR×4 + PreFfn/PostFfn×57） | — | 95/95 | 同源漂移 | — | — |
| **lfull（enc_afull_ffn）** | **SwooshLFull×57** | 99/99 | **100.00%** | **0** | **0** |

conv-only 与 afull 的三项指标**完全逐字节相同**，证明 SwooshLFull 的贡献为零误差——A 方案此前被判“精度不稳”实为 conv 段背锅。

**token 验收（base=xasr_sim，4 线程）**：

| 模型 | ext_kali | v3_60 | v4_60 | e_crop10_40 | e_crop20_60 | e_noise | e_gain05 | ext_easy_60s |
|---|---|---|---|---|---|---|---|---|
| B(hybrid2) | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| 叠加(SwooshR+Pre/Post) | PASS | PASS | **FAIL**(@2) | PASS | PASS | PASS | **FAIL**(@87) | PASS |
| **lfull(FFN单pass)** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |

**速度（设备已热降频，三方案交错 3 轮，encode/60s）**：sim 10579/10928/10933ms，hybrid2 7973/8365/8484ms，lfull 8357/9575/8009ms → lfull 与 B 持平（均在 8.0–8.5s 带）。冷机历史值：sim 8223、conv 7910、afull 最佳 6903。**lfull 的冷机净增益尚需复测**。

**下一步**：`enc_lfull` 已是“比 A 更安全、比 B 更融合”的候选，但速度未胜 B；真正解锁 ~12% 需修 conv SwooshR 漂移（怀疑 4 簇常量派生或 op 序，非 exp/log——exp/log 已 100%）。修好后 A 全融合可重判。

**产物**：`work_kernel/models/enc_afull_ffn.onnx`（154559676B，57 SwooshLFull）、`tools/fuse_swoosh_l_full.py --ffn-only`（新增开关）、`tools/fuse_swoosh_stack.py`（conv SwooshR + FFN Pre/Post 叠加版）、`work_kernel/models/enc_stack.onnx`（154648167B）、设备目录 `/data/local/tmp/xasr_lfull`、`/data/local/tmp/xasr_stack`、dump `e_{b,f,a,l}.bin` 与 `s_{b,s,l}_*.json`。

### 第九轮续 2 · 组合方案 `enc_combo`：逐位 + 比 B 快约 6%（2026-11-22）

**结论先行**：`enc_combo` = **conv 用 B 的 Pre/Post（含 ORT Exp/Log）+ 57 FFN 用 SwooshLFull 单 pass**。encoder **786435/786435 = 100% 逐位（max_abs=0）**，8 条输入 token 全 PASS，且实测比 B（hybrid2）**快 5.9–7.5%（均值 ≈6.5%）**、比原模型快 8–10%。custom 节点仅 65 个（B 为 122）。

**构建依据**：两块分别证明逐位——conv Pre/Post 见 B 方案多输入全位；FFN SwooshLFull 见 `enc_lfull` 的 encoder 100% 逐位。组合后 encoder 仍 100% 逐位，说明两者正交、无相互放大。

**token 验收（base=xasr_sim vs combo，4 线程，8 条输入）**：ext_kali 106、v3_60 292、v4_60 64、e_crop10_40 163、e_crop20_60 221、e_noise 326、e_gain05 328、ext_easy_60s 325 —— **全部 ids_exact=True、sim=100%**。

**速度（3 轮交错，encode/60s；第 1 轮 sim 处热态）**：

| 轮 | sim | B(hybrid2) | **combo** | combo vs sim | combo vs B |
|---|---|---|---|---|---|
| 1 | 10635ms | 7942ms | **7449ms** | −30.0% | −6.2% |
| 2 | 8453ms | 8171ms | **7556ms** | −10.6% | −7.5% |
| 3 | 8631ms | 8432ms | **7931ms** | −8.1% | −5.9% |

combo 均值 7645ms（RTF≈0.127 含负载更优），B 均值 8182ms。

**遗留**：conv 的 SwooshR 单 pass 仍有漂移（21.88% 逐位、mean_abs 0.0106），拓扑与常量已核对无误（4 簇：c0=1.0×3 与 4.0×1、k4=0.08、k0=1.0、c5=0.313/0.035，12 节点序列与核内公式逐步一致），故怀疑**核内实现**（非图手术）。修掉它才能把 afull 的 ~12% 拿回来；当前 combo 已是"精度零损 + 比 B 快 6%"的更优生产候选。

**产物**：`work_kernel/models/enc_combo.onnx`（154557340B）、`tools/fuse_swoosh_combo.py`、`tools/inspect_conv_clusters.py`、设备 `/data/local/tmp/xasr_combo`、dump `e_c.bin` + `s_c_*.json`。

### 第九轮续 3 · SwooshR 漂移根因：ORT 输出对线程/缓冲布局敏感，非核错（2026-11-22）

**结论先行**：SwooshR 单 pass 的 0.01 级漂移**不是内核数学错**，而是**改动图结构后 ORT 自身数值路径改变**。证据链（全部设备实测，v4_60）：

| 实验 | 结果 | 含义 |
|---|---|---|
| 内核 vs ORT 12 节点序列（4 万样本 x∈[-100,100]） | **40000/40000 = 100% 逐位，max_ulp=0** | 核数学与 ORT 完全一致 |
| 该簇 12 节点**原样重写**（同 op/常量/张量名，只改 node name） | **encoder 100% 逐位** | 图手术本身无害 |
| 只融合这 1 个 conv 簇 | **21.8757% / mean 0.0106 / max 0.5254**（与 4 簇版三项完全相同） | 漂移源自该簇位置，且一次就足以放大全图 |
| 该簇融合模型 **@1 线程 vs base@1** | **100% 逐位** | 1 线程下完全正确 |
| c5 故意改成 100.0 | mean 0.317 / max 2.65 | 属性确实传入内核（参数链路无误） |
| 把 op 改串行（不用 par_for）@4 线程 | 仍 21.8757% | **不是 par_for 分块问题** |
| **base 自身 4 线程 vs 1 线程** | **6.25% 逐位、mean 0.0137、max 0.483** | **ORT 的 encoder 输出本身不是线程不变** |

**判读**：ORT 在 4 线程下的 fp32 Conv/MatMul 累加路径与缓冲区对齐会随图结构变化；SwooshR 融合删掉 12 个节点（含 Exp/Log）→ 内存分配与算子调度改变 → 累加次序变化 → 1% 级漂移，经 115 状态反馈放大到 78% 元素。**这不是能靠修内核消除的**；要 4 线程逐位就必须保留原节点集合，与“单 pass 融合”本质矛盾。故 A 全融合的 ~12% 在保精度前提下沉没；`enc_combo` 的 ~6% 是当前上限（其节点集合变化恰好不扰动 ORT 的数值路径，8 输入 + encoder 全逐位已证）。

**新增产物**：`tools/gen_swoosh_probe.py`（12 节点探针图 + swoosh_xs.bin 4 万样本）、`crates/xasr-cli/examples/probe_swoosh.rs`（ORT 序列 vs 融合核逐位比对）、`tools/fuse_one_cluster.py`（单簇 fuse/verbatim 对照）、`tools/diff_layout.py`（漂移分布）、模型 `enc_one_fuse.onnx` / `enc_one_verbatim.onnx` / `enc_one_c5big.onnx`、dump `e_o1f/e_o1v/e_c5/e_t1b/e_o1s/e_b4s.bin`。

### 第十轮 · 定档 combo：与 APP 现役生产模型同机对比（2026-11-22）

**结论先行**：`enc_combo` 定档。相对 APP 当前挂载的 `models_1920_int8/sim`：

- **encode 中位 8240→7595 / 8701→7412 / 8181→7198 ms**，即 **−7.8% / −14.8% / −12.0%**；取最优样本对比 **−9.6% / −11.8% / −11.5%**，三个音频稳定落在 **9~12%**。
- **encode RTF 0.136~0.145 → 0.120~0.127**（最优 RTF 0.130~0.135 → 0.118~0.120）。
- **精度零损失**：encoder 输出 vs base **100% 逐位**；三条音频 **token id 逐个相同**（325/325、64/64、292/292），**识别文本完全一致**。
- 附带收益：模型加载 3.6s → 3.3s（节点少 ~300），模型体积 154636721B → 154557340B。

计时（M600 Pro，`--threads 4 --tail-pad 2.1`，60s 音频，两模型交错交替跑，各 9~14 次）：

| wav | base 中位/最优 (RTF) | combo 中位/最优 (RTF) | 提速（中位/最优） |
|---|---|---|---|
| ext_easy_60s | 8240 / 7811 (0.137/0.130) | 7595 / 7062 (0.127/0.118) | **7.8% / 9.6%** |
| v4_60 | 8701 / 8086 (0.145/0.135) | 7412 / 7134 (0.124/0.119) | **14.8% / 11.8%** |
| v3_60 | 8181 / 8099 (0.136/0.135) | 7198 / 7171 (0.120/0.120) | **12.0% / 11.5%** |

**注**：墙钟有 7.0~10.7s 的双峰抖动（DVFS/热载），故同时给中位与最优两列；`/system/bin/time` 的 CPU 时间因 ORT 线程自旋同样不稳定，不作主指标。

**生产候选包**：`models_1920_int8_swoosh_combo/sim/`（encoder=enc_combo，decoder/joiner/tokens 与原生产一致，encoder sha256 前缀 `874C94B418C9855F`），已推设备 `/data/local/tmp/xasr_combo_pkg` 实测可跑、文本与 base 相同。

### 第十一轮 · 算子级 profiling + 线程档位（还能提升多少的实证账本）

**结论先行**：还能，最大两块是「int8 动态量化 23%」和「纯数据搬运 17%」；另外意外发现 **combo 在 6 线程下再快 ~20%**（base 不涨），但会带来精度漂移与热载尖峰两个风险。

**算子级分布**（combo@4，`--profile`，e_crop10_40，节点总耗时 6.8s，chrome-trace 聚合）：

| 类别 | 占比 | 说明 |
|---|---|---|
| DynamicQuantizeMatMul | **23.0%**（3984 次） | 每 chunk×per-head 重复动态量化（每次要扫 min/max） |
| Conv 8.4% + FusedConv 1.8% | 10.2% | 82 个 fp32 Conv |
| MatMulInteger | 7.1%（912 次） | 权重 int8 |
| **纯数据搬运**：Transpose 5.1 + Slice 4.4 + Concat 3.1 + Reshape 2.9 + Split 1.9 | **17.4%** | 不改变数值，天然可逐位优化 |
| 元素级：Add 6.3 + Mul 4.6 + Sub 3.5 | 14.4% | 含未融合 LayerNorm（ReduceMean 20 / Pow 40） |
| Where | 3.2% | attention mask |
| Swoosh 系：LFull 4.2 + Pre 1.6 + Log 2.2 + Exp 2.0 | 10.0% | FFN 侧已榨干；残余 Log/Exp 属软加簇，已判无增益 |

**线程档位**（v4_60，combo）：4T 7700~8946 / 5T 6531~7668 / **6T 6121~6653** / 7T 7372~7752 / 8T 9648~10098。base：4T≈7800、6T≈7900（**base 不随线程涨，combo 涨**）。
6T 下 combo vs base：v4_60 6655/7524/6634 vs 9777/8396/7747（中位 **−20.7%**）；ext_easy 6761/8009/6734 vs 9872/7911/9058（中位 **−25.4%**）。

**两个风险（必须知道）**：
1. 精度：combo@6 相对生产 base@4，8 条输入 **6/8 文本完全一致，ext_easy_60s 与 e_noise 文本变化**（ids 46/324、188/326）。**但 base@6 vs base@4 的差异与之一模一样**（46/324、188/326）→ 漂移纯由线程数引起，与模型无关；combo@6 vs base@6 仍 **100% 逐位**。
2. 热载：6T 在长时间连跑末尾出现 11.5s 尖峰（v3_60 两次），需温控/长稳测试。

**路线排序（收益/风险）**：A 线程档位 6（+20~25%，零代码，需 CER 或 fp32 参考裁决）> B 搬运消除 17%（上限 8%，天然逐位）> C 动态量化合并 23%（4~6%，非逐位）> D 元素级/LayerNorm 打包 14%（4~6%）> E Conv int8 8%（历史 QDQ 失败，不建议）> F 残余 Swoosh（已判无增益）。

### 第十二轮 · fp32 参考裁决：6 线程不掉精度（定档组合 = combo + 6 线程）

**裁决方法**：用 `models_1920/eval_dir` 的 **fp32 encoder**（592MB，与 int8 同元数据 T=205/decode_chunk_len=192）在 `--threads 1` 出真值（单线程无调度抖动），比较 base@4 / base@6 / combo@6。

**encoder 数值距离（vs fp32@1）**：

| wav | base@4 | base@6 | combo@6 |
|---|---|---|---|
| v4_60 | mean_abs 0.02272 / rms 0.04108 | 0.02324 / 0.04095 | 0.02324 / 0.04095（与 base@6 逐位同） |
| ext_easy_60s | 0.01905 / 0.02685 | 0.01876 / 0.02778 | 0.01876 / 0.02778（与 base@6 逐位同） |

→ 4T 与 6T 距真值 **同一量级（差 ≤3%）**，6T 不是劣化。

**文本 CER（vs fp32 真值，去标点后字符级编辑距离）**：

| wav | base@4 | base@6 | combo@6 |
|---|---|---|---|
| v4_60（58 字） | **3.45%**（2 编辑） | **3.45%**（2） | **3.45%**（2） |
| ext_easy_60s（301 字） | **0.66%**（2） | **0.66%**（2） | **0.66%**（2） |

→ **三者 CER 完全相同**。此前"6T 下 2/8 文本变化"属于同一 CER 水平内的等价抖动（int8 模型本身的临界敏感），非精度劣化。

**热稳（6T，ext_easy 连跑 10 次）**：6021 / 6045 / 8023 / 7322 / 6135 / 6171 / 6172 / 6265 / 6322 / 8128 ms，中位 **6219**，两次尖峰 8.0/8.1s（≈ 生产 8.2s，最坏不劣于现役），电池温度 24.0℃→24.6℃。更长连跑曾见 11.5s 尖峰，仍需注意。

**定档综合（vs APP 现役 base@4）**：ext_easy 8240→6219 ms（**−24.5%**，RTF 0.137→**0.104**）；v4_60 8701→6655 ms（**−23.5%**，RTF 0.145→**0.111**）。相比定档前（combo@4，−9~12%）再翻一倍。

**落地动作**：模型包不变（`models_1920_int8_swoosh_combo/sim/`），只需 APP 侧把 ORT encoder 会话的 `intra_op_num_threads` 由 4 改为 6（其余保持不变）。

### 第十三轮 · 两块"可挖空间"的实测清查（精度前置，2026-11-22）

**结论先行**：原计划的「合并 per-head DQ」**不成立**（零重复），真金在**元素级链融合**——1023 条可融合边、覆盖 79% 的 Mul/Add/Sub，估 **~8%**，且**天然逐位**（逐元素、无归约，运算次序不变即比特一致）。

**1) 动态量化 23% 的真相**

- 308 个 DynamicQuantizeLinear，**输入张量 308 个全不同 → 重复量化 0 条**。每个 head 的切片本来就有各自的 min/max 与 scale，合并会改 scale ⇒ 非逐位，且**本来就没有重复扫描可省**。"合并 per-head DQ 估 4~6%" 作废。
- DQ 的输入来源：Add 146 / Reshape 39 / SwooshLFull 57 / Sub 38 / Mul 19 / 其他 9。
- 想靠"producer+DQ 融合"省一遍读：只有 **57 条**（Mul 19 + Sub 38）是单消费者可直接融；**Add 的 146 条全部还有别的消费者**（fanout=2/3/6），融合要么重算要么改结构 ⇒ 净收益估仅 1~2%，且会打断 ORT 已有的 DQ+MatMul 融合。**建议放弃。**

**2) 纯数据搬运 17.4% 的真相**

- 可抵消模式**一个都没有**：Reshape→Reshape 0、Transpose→Transpose 0、Slice→Concat 重建 0、Concat 单输入 0、恒等 perm 0。
- 370 条 ≥3 的布局链，链型以 `Unsqueeze>Concat>Reshape`、`Concat>Reshape>Transpose`、`Slice>Reshape>Transpose` 为主；Shape/Gather 元数据链已被 ORT 常量折叠掉（profile 里 Shape/Gather 不出现）。
- 故只能做**链式单趟拷贝**（把 3~6 个连续布局算子压成一次 gather-copy），上限 ~8%，天然逐位，但需要通用动态形状索引内核，工作量大、小张量上还可能被 dispatch 开销吃掉。

**3) 新发现的更优目标：元素级链（14.4%，1470 ms）**

- Mul/Add/Sub 共 1787 节点，**1023 条可直接融合的相邻边**（Mul→Add 349、Mul→Mul 294、Add→Add 174、Mul→Sub 67…），**覆盖 1413 节点（79%）**。
- 融合后节点数 1413 → 390（省 1023 次中间张量的写+读）。按 profile 每节点均值 ~85 µs 估，可省 **~550 ms / 6.79 s ≈ 8%**。
- **精度：逐元素、无归约、f32 同序运算 ⇒ 天然比特一致**，属于"零精度风险"类。

**路线修正**：先做元素级链融合（8%，逐位，可行），再做布局链单趟（上限 8%，逐位，重），DQ 侧只保留 57 条单消费者可选、收益 1~2% 排最后。

### 第十四轮 · 元素级链融合落地：精度逐位达成，但收益判死（8% 估计作废，2026-11-22）

**结论先行**：`ElementwiseChain` 内核 + 图手术全部落地，**精度红线完美达成**（encoder 逐位 0 差异、8 输入 token 全同）。但**真机无可测速度增益（≈0%，落在 ±1.5% 噪声内）**——第十三轮的 ~8% 估计作废，根因是**可逐位融合的覆盖远小于估计**。元素级链方向就此判死，不再投入。

**1) 覆盖真相（为什么 8% 没了）**

375 条极大 Mul/Add/Sub 链里，真正能逐位融合的只有 **59 条**（吸收 123 节点 → 59 核，净省 64 条中间张量写读）。其余被两类「天然不可融」吃掉：

| 类别 | 条数 | 为什么不能融 |
|---|---|---|
| 量化 scale 标量链 `Mul(x_scale, w_scale)` | **274** | 两边都是 0 维标量，1 元素运算，融了也省不到访存 |
| 改形广播（norm/秩扩张） | **42** | 如 `Mul((1,96,1),(1,96,192))`、`Add((768,12),(1,768,12))`，输出形状≠acc 形状，与「输出同 acc 形」的单 kernel 前提冲突 |
| 可融张量链 | **59** | 同形 / 标量 / 后缀广播（≤1 非 1 维）/ 后缀同布局 |

即 14.4% 的元素级耗时里，大头是标量 scale（张量极小）和改形 norm（融不了），剩下可融的 59 条又多是小张量短链 → 实测增益被 dispatch 开销与噪声淹没。

**2) 实现要点**

- 内核 `crates/xasr-core/src/ewchain.rs`：`prog=[op,src,...]`（0=Mul/1=Add/2=Sub，src<0→consts 标量），输入 0 必须全形 acc。operand 4 模式（contig/scalar/period-contig/period-scalar）+ **后缀同布局 contig**（`(192,96)` vs `(1,192,96)`）；`analyze()` 按运行时实际形状硬校验，不匹配报错而非算错。NEON 4 宽 + 标量尾，`par_for` 块 8192。逐元素独立 f32 加减乘、同序 → 天然逐位。`infer_shape` 复制输入 0。
- **形状来源换血**：ONNX 静态推断在动态 Reshape/Expand（shape 参数运行时 Concat）处级联断链，补种也推不动下游。改为 **PC 用 ort 真跑一遍**（自定义算子换 Identity、N=0 冷启动、6101 中间张量全加成输出）导出 `runtime_info.json`（6218 张量真实形状+dtype），工具据此判融合，稳定可靠。
- **ORT 形状壁垒**：链输出与 acc 输入补「符号秩」value_info（只给秩、维全符号），否则下游 MatMulInteger 静态推断报 wrong rank(0)。
- 工具 `tools/fuse_ewchain.py`：Mul/Add 按 numel 交换让全形侧作 acc（交换律逐位不变）；Sub 保序不交换。`--limit/--all`。

**3) 精度验收（红线）**

| 项 | 结果 |
|---|---|
| ext_easy_60s encoder vs combo@4 | **逐位 0 / 786435** |
| v4_60 encoder vs combo@4 | **逐位 0 / 786435** |
| 8 输入 token（ext_easy/ext_kali/v3/v4/crop10_40/crop20_60/noise/gain05） | **8/8 ids 全同** |

**4) 速度（6T，交错 10 对，去 top2 尖峰修剪中位）**

| wav | EW 修剪中位 | combo 修剪中位 | 差异 | EW min / combo min |
|---|---|---|---|---|
| ext_easy_60s | 7019 | 6960 | **+0.8%** | 6676 / 6692 |
| v4_60 | 7657 | 7200 | +6.3%（热节流伪影） | 6885 / 6865 |

ext_easy 完整 10 对差异在噪声内；v4 段设备持续发热出现 10~12.4s 尖峰，中位差是热伪影（两者 min 几乎相同）。**最佳值口径 EW≈combo，无增益**。

**判决**：元素级链融合精度零风险但收益≈0，方向关闭。剩余可选路线：**布局链单趟拷贝**（Transpose/Slice/Concat/Reshape 17.4%，上限 ~8%，天然逐位，但需通用动态形状索引内核、工作量大、小张量可能被 dispatch 吃掉）——是否投入待用户定夺。DQ 侧 57 条单消费者（1~2%）仍排最后。

**本轮新增**：`crates/xasr-core/src/ewchain.rs`、`tools/fuse_ewchain.py`（运行时形状版）；`C:\xasr-target\calib\out\fused\` 下 `runtime_info.json`、`enc_allout.onnx`、`mk_allout2.py`/`run_info.py`（形状导出）、`e_ewall*.bin`/`t_ewall*.json`/`ewa_*.json`（逐位/token）、`tm_res.txt`/`tmstat.py`（计时）。设备 `xasr_ew100/`、`xasr_ewall/`、`xasr-cli-ew`。模型 `work_kernel/models/enc_ew100.onnx`（43 链试点）、`enc_ewall.onnx`（59 链全量）。

---

## 十五轮：布局链单趟拷贝融合（LayoutChain，76 链）——逐位零差异 + 真实 ~1.5-2.7% 加速（2026-11-22）

接第十四轮末尾的可选路线，用户拍板"啃"。本轮把 Reshape→Transpose / Transpose→Reshape 布局链合成单趟拷贝自定义算子，**精度逐位完美且拿到真实增益**（元素级是 0，布局有真金）。

### 15.1 侦察修正：布局的钱只在 R/T 实拷贝，Concat/Slice 是免费 view

- profile 耗时真相：布局四算子总 kernel ~1.11s（~16% encode），但 **Concat 341ms / Slice 169ms / Unsqueeze 83ms 在 profile 里耗时全 0**——ORT 把它们当 view/零拷贝，融它们零收益。真正花钱的只有 **Reshape+Transpose 实拷贝**。
- 纯 R/T 链共 **182 条、全是长度 2**（124 R>T + 58 T>R），主导形态是注意力头拆分：`(T,B,C)→reshape(T,B,H,D)→transpose(2,1,0,3)→(H,B,T,D)`，`out[h,b,t,d]=in[t,b,h*D+d]`，最内维 d 连续。
- 其中 **76 条 reshape_shape 是常量 initializer（含 -1，运行时可推断）**；106 条是动态 Concat（cache 相关，2-4 个未知维，需符号形状引擎，本轮不碰）。

### 15.2 内核与图手术

- `crates/xasr-core/src/layout.rs`：`LayoutChainOp`，attrs mode(0=R>T/1=T>R)/perm/reshape_shape。统一索引映射 `src_idx[j]=drive_idx[inv_perm[j]]`（drive/src 按 mode 定）。**不 override infer_shape**（ORT 默认 no-op），输出秩靠离线符号秩 value_info；-1 维运行时按 numel 推断。
- **性能关键：内层连续块拷贝快路径**。第一版逐元素 odometer 虽逐位对但 LayoutChain=309ms（比 ORT 还慢）；改成"外层 odometer + 内层 `copy_nonoverlapping` 整块 d 维"（条件 `inner_src_dim==r-1 && src_strides[r-1]==1`，块按 inner 对齐）后 **91.4ms，2.07×**。修了两个偏移 bug（块切片内 oflat 须减 base；outer_strides 须按 outer_shape 重算）。
- `tools/fuse_layout.py`：筛 len2、R>T/T>R、尾非 graph 输出、f32、单消费者、常量 shape；替换为 LayoutChain + 补符号秩 value_info。`--limit 100` 实际融 76 链（常量形状全覆盖）。

### 15.3 验收（精度红线全过）

| 项 | 结果 |
|---|---|
| encoder 逐位（e_ly100b vs e_c4，ext_easy） | **0 / 786435 差异** |
| token 8 wav（ly2_* vs c4_*） | **8/8 全同** |
| segfault / 崩溃 | 无 |

### 15.4 收益（节点精确匹配，免疫热漂移）

- **主判据**：复刻 76 链筛选逻辑重建 152 个被融节点名，按 `<节点名>_kernel_time` 精确求和——combo(prof_c2) 这 152 节点 R+T = **189.0ms** → LayoutChain(prof_ly2) = **91.4ms**，**2.07×，净省 97.6ms ≈ 1.50% encode**。
- 墙钟佐证（10 对交错 ext_easy@6，去 top2 修剪中位）：combo 6606ms / ly 6430ms → **−2.66%**（min 5949/5973 持平）。⚠️ 见十六轮 16.3：该数含顺序偏置，后续平衡顺序/冷却配对复核噪声 ±10%，**墙钟不作判据**。
- ⚠️ prof_ly2 总耗时比 prof_c2 低 ~30% 是**热状态伪影**（未融节点也莫名大降），**不可引用总差为收益**；热归一后保守 ~0.9-1.5%。综合：**真实 ~1.5-2.7% 增益**。

### 15.5 判决与后续

**判决**：布局链融合（76 静态链）**逐位零风险 + 真实 ~1.5-2.7% 加速，方向成立、可定稿**。叠加 combo+6T（−24%）后累计 ~−25~26%。剩余 106 动态链需符号形状引擎解析多未知维，成本高、上界有限（再 ~1-2%），是否投入待定。元素级（十四轮）已判死，布局是本轮唯一拿到正收益的融合方向。

**本轮新增**：`crates/xasr-core/src/layout.rs`（优化版快路径内核）、`tools/fuse_layout.py`；`lib.rs`/`swoosh.rs` 注册 LayoutChainOp；模型 `work_kernel/models/enc_ly100.onnx`（76 链，已推设备 `xasr_ly100/encoder.onnx`）；binary `xasr-cli-ew`（含 ewchain+layout）。`C:\xasr-target\calib\out\fused\` 下 `prof_c2.json`/`prof_ly2.json`、`ly_precise.py`（节点匹配主判据）、`dyn_analysis.py`（动态链分类）、`e_ly100b.bin`/`t_ly100b.json`/`ly2_*.json`（逐位/token）、`ly2_res.txt`/`ly2_stat.py`（墙钟）。

---

## 十六轮：布局版定稿挂载（combo_ly 正式包，2026-11-22）

用户拍板"定稿挂载"。把第十五轮验证过的 76 链布局融合叠进 combo 定档包，产出正式包并做端到端验收。

### 16.1 定稿包

`models_1920_int8_swoosh_combo_ly/`（与 `models_1920_int8_swoosh_combo` 并列，原包保留不动）：

| 文件 | 大小 | 说明 |
|---|---|---|
| `sim/encoder.onnx` | 154,560,333 B | enc_ly100（Swoosh 65 簇 + LayoutChain 76） |
| `sim/decoder.onnx` | 11,309,084 B | 同 combo |
| `sim/joiner.onnx` | 2,581,422 B | 同 combo（int8） |
| `sim/tokens.txt` | 58,806 B | 同 combo |

encoder 内自定义算子统计：`com.xasr::SwooshPre`×4、`SwooshPost`×4、`SwooshLFull`×57、`LayoutChain`×76；**无 external data**，单文件自包含。包内 `README.md` 写明运行要求。

### 16.2 端到端验收（真机，8 wav @6，定稿包 vs combo 包）

| 项 | 结果 |
|---|---|
| token（c6_* vs ly6_*） | **8/8 全同**（324/106/292/64/163/221/327/328 token） |
| encoder 逐位（ext_easy） | **0 / 786435** |
| 异常/崩溃 | 无 |

### 16.3 ⚠️ 墙钟判据修正（重要）

第十五轮写的"10 对墙钟 −2.66%"经复核**不可作为证据**：该轮固定"LY 先跑"，存在顺序偏置；后续平衡顺序的 6 对测试（ext_easy +1.20%、v4 +0.91%、noise +8.45%）与冷却后 8 对配对测试（单对差 −11.8%~+16.5%）方向来回摆；再加大样本 12 对交替配对，单对差 −16.4%~+41.6%，配对差中位 **+1.6%**（LY 略慢）。**这台设备墙钟噪声 ±20%~40% 量级，1.5% 效应完全淹没在噪声里，任何墙钟 A/B 都不能判 1.5% 级差异。**

唯一可靠判据仍是 **op 级 profile 节点精确匹配**：同一进程内同一 profile 机制，被融的 152 个 R/T 节点合计 **189.0ms → LayoutChain 91.4ms（2.07×）**，净省 97.6ms ≈ **1.5% encode**。这是内核工作量减少的直接测量，不受整机调度噪声影响。

### 16.4 挂载要求（必须满足，否则加载失败）

- 运行时必须注册 `com.xasr` 算子域：`xasr-core::encoder::open_session_tuned()` 已注册（含 LayoutChainOp）；`xasr-cli`、`xasr-jni`（GIme `XasrNative`）均走该路径，**可直接加载**。
- **标准 `sherpa-onnx-2.0.1.aar` 不含该域**（已扫 AAR 的 so，`Swoosh/EwChain/LayoutChain/xasr` 字符串均为 0），用它加载本包会 not-implemented；`android/sherpa-bench` 仅适合跑 base 模型。要挂本包需：① APP 改走 `libxasr_jni.so`（推荐，零改造）；② 或把 xasr 算子注册进自编 sherpa-onnx。

### 16.5 判决

**布局版定稿包成立**：精度逐位零差异 + 8/8 token 同，与 combo 包**输出完全等价、零风险**；op 级 profile 显示被融子集省 ~1.5% encode，但端到端墙钟在 ±20-40% 噪声内**无法验证**（12 对配对中位反而 +1.6%）。因此它是"零风险、收益存疑"的候选：换包不会变差（同精度、同为 6 线程、内存略同），但也不能指望可感知的提速。是否替换由用户按产品口径决定。元素级 0 收益已判死；动态链 106 条需符号形状引擎，暂不投入。

**本轮新增**：`models_1920_int8_swoosh_combo_ly/`（正式包 + README）；设备 `xasr_combo_ly/`；`C:\xasr-target\calib\out\fused\` 下 `c6_*.json`/`ly6_*.json`（@6 token）、`ly6_tok.py`、`ly6_ab*.txt`/`ly6p2.txt`（墙钟复核）、`chk_pkg.py`（包校验）。

---

## 十七轮：线程自适应接入（device 档位 + 温度降档，2026-11-22）

用户要求把"智能调节"扩到线程数。本轮做了三件事：量化 4T/6T 压力、在 `xasr-core` 加设备档位、**修掉 APP 侧线程写死 2 的问题**。

### 17.1 4T vs 6T 的压力实测（combo 包，ext_easy，各 8 次）

| 指标 | 4T | 6T | 差异 |
|---|---|---|---|
| 单次 encode 中位 | 7147ms | 7008ms | −1.9%（噪声内） |
| **单次 CPU 时间**（/proc/stat，HZ=100） | **40.96 CPU-秒** | **49.29 CPU-秒** | **+20.3%** |
| 平均占用核数（系统口径） | 5.7 核 | 7.0 核 | 72%→88% |
| 电池温度（10 连跑） | 31.3→31.9℃ | 31.4→31.1℃ | 均 <1℃ |

结论：线程 +50%，实际 CPU 时间只 +20%（核多会触发 DVFS 降频、并行效率不线性）；短时温升无感，风险只在长任务热尖峰。设备拓扑实测：**12 个在线逻辑核，6×A55（cap=544）+ 6×A75（cap=1024）**，这解释了 6T 为什么最优。

### 17.2 框架侧：`xasr-core::device`

- **规则**：`threads = 在线逻辑核数 / 2`，clamp 3..=6 → 12 核→6、8 核→4、6 核→3、4 核→3。
- `apply_temp(t, °C)`：≥38℃ → 4，≥42℃ → 3。
- `open_session_tuned(..., threads=0, ...)` 自动走 auto；显式值不变（向后兼容）。
- `xasr-jni` 的 `create(..., threads, ...)`：`threads<=0` 走 auto（Java 可传 0）。
- CLI 新增 `--threads auto`（启动打印 `threads: auto -> 6 (online cores = 12)`）。

### 17.3 修掉 APP 的线程断点（关键）

GIme `AsrEngine.startRust()` 原来用 `asrThreads(dir)`，**默认返回 2**，`DeviceProfile.threads` 只传了 batch/spin —— 也就是说 combo 的 −24% 在 APP 整段字幕路径上从未生效（实际一直 2 线程）。

改动：

| 位置 | 改动 |
|---|---|
| `DeviceProfile` high 档 | 线程由写死 4 改为 `max(3, min(6, cores/2))`；新增 `applyTemp()`：≥38℃→4、≥42℃→3（BatteryManager 取温度） |
| `AsrEngine.startRust()` | 改用 `DeviceProfile.of(ctx).threads`；debug 仍可用 `files/asr/.threads` 覆盖（新增 `debugThreadsOverride`） |

### 17.4 验收

| 项 | 结果 |
|---|---|
| `cargo test -p xasr-core --lib device` | **2/2 通过**（核列表解析、温度降档） |
| 真机 `--threads auto` | `auto -> 6 (online cores = 12)` |
| auto vs 显式 6，8 wav token | **8/8 相同** |
| 显式 6 的精度基线 | encoder 逐位 0/786435（见十五轮） |

**判决**：线程自适应成立——高端 12 核机自动取 6，低端 8 核机自动落 4，热了自动降档；且 APP 从"实际 2 线程"修正为按档位 6，这是比布局融合大一个数量级的真实收益。

**本轮新增**：`crates/xasr-core/src/device.rs`、`encoder.rs`（threads==0）、`xasr-jni/src/lib.rs`（threads<=0）、`xasr-cli/src/main.rs`（`--threads auto`）；GIme `DeviceProfile.java`/`AsrEngine.java`；设备 `xasr-cli-auto`、`auto/*.json`；本地 `auto_tok.py`。

---

## 十八、APP 实机验证（线程自适应已上线）

### 18.1 装机

`adb install -r app-release.apk`（70,075,151B，1.1.9/24）→ Success；`am start` 正常，PID 4808，无 dropbox 崩溃，首页/视频页/收藏夹可用。

### 18.2 线程真的生效了（硬证据）

路径：视频收藏 → 默认收藏夹 → P1（1:32:47）→ 播放 → 触发字幕生成。

| 观测 | 数据 |
|---|---|
| 触发前进程线程 | 58 |
| 字幕识别中（40.16%） | 78，其中 comm=`gime-subs` **恰好 6 个** |
| 这 6 个线程 4s utime 差 | 577 / 607 / 620 / 628 / 636 / 605 ticks（均衡，全在跑） |
| 进程 CPU | **632% user ≈ 6.3 核**（历史 4T≈5.7 核、6T≈7.0 核） |
| 电池温度 | 27.8℃，无 ANR/崩溃 |

结论：ORT intra 池线程继承创建者名 `gime-subs`，6 个线程均衡满载 —— `DeviceProfile` → `startRust` → `XasrNative.create(threads=6)` 整条链路在 release 包里确实通了。17.3 的"APP 实际只有 2 线程"断点已修复。

### 18.3 未闭合的前提（重要）

设备里装的模型仍是 base 包（清单 sha256 `ffb6733d…` / 168,586,449），**combo 从未上线**。而 base 的 encode 对线程不敏感（历史 base 4T≈7800ms、6T≈7900ms），所以现在这 6 线程拿不到 −24%，只是"通道修好了"。

要真正吃到收益，必须把 combo 整包（`models_1920_int8_swoosh_combo`，encoder 154,557,340）发上去：打 zip → 改 `AsrModels` 的 size/sha256 → Gitee 分卷 → 重打 APK。设备已 root 不可用（`su` 无权限、release 不可 `run-as`），无法绕过发布直接替换 `files/asr/xasr/`。

### 18.4 combo 模型落地手机（实机生效）

设备是 release + 无 root，`su`/`run-as` 都进不去。做法：装 debug 包（同 release keystore，可覆盖且保数据）→ 走框架自带的本地链路 `files/asr/.model_url` 覆盖 + `adb reverse tcp:8000` + PC 起 HTTP。

| 步骤 | 结果 |
|---|---|
| 打 combo 整包（4 文件 store 压缩） | 168,507,068B，sha256 `d092f189…0bb0a4d` |
| debug 关掉 Gitee 首源（`USE_GITEE_MODELS = !BuildConfig.DEBUG`） | 直链分支才吃 `.model_url` |
| APP 内下载→校验→解压 | 4 秒下完（≈38MB/s，走 127.0.0.1:8000），sha 校验通过，`encoder.onnx` = **154,557,340** |
| 设置页 | 本地字幕模型「已就绪／当前使用中」 |
| 队列实跑 | `识别进度 190/324`，P10 集 371 段字幕文本正常（"SSH协议与远程访问"…） |
| 线程 | 识别进程中 `gime-subs` 6 个，CPU ≈6.3 核 |

**注意**：设备上现在是 debug 版（逻辑与 native 库和 release 完全一致，只是多了日志与 .model_url 覆盖能力）。要回到 release，必须先把 combo 包正式发上去（改 `MODEL_URL` + Gitee 分卷 + 清单 size/sha），否则 release 版一旦让用户重下模型，size/sha 与旧公网包不符会校验失败。

---

## 十九轮：QGEMM 自定义内核逐位对齐验证（判活，2026-11-22）

**问题**：combo@6T 后 encoder 剩余最大块是 GEMM 本体（~47%：DQMatMul 23% + MMI 7% + Conv 10% + fp32 MatMul 3%），从未动过 ORT 自己的 QGEMM 内核。第七轮原型已证手写 sdot 单核 A75 达 ORT 单线程 2×。本轮做「单算子逐位对齐」判死/判活，不赌集成。

**判决（结论先行）：判活。** 手写 NEON sdot QGEMM + u8×s8 零点校正 + requant，在真机 ARM + 生产 libonnxruntime.so 1.27 上，与 ORT 融合算子 `DynamicQuantizeMatMul` **逐位一致（0 差异 / max_ulp=0）**，12/12 压力用例全过。整数累加天然逐位（整数可结合），唯一浮点敏感的 requant 次序已锁定为 `float(acc)*(ascale*bs)+bias`（先合 scale 再乘，非先乘 ascale 再乘 bs）。

### 19.1 生产子图与 ORT 融合形态

`DQL(A)->MatMulInteger(Aq,B_i8,Azp,bzp=0)->Cast(f32)->Mul(ascale*bs)->Add(bias)`，ORT 全图优化融成**单个 `DynamicQuantizeMatMul`**（含 bias）。权重 zp 恒 0（对称量化）。PC ort1.27 与设备 ARM 输出逐位相同。

### 19.2 对齐内核（examples/qgemm_align.rs）

- **量化复刻 ORT DQL**：min/max 含 0；`scale=(max-min)/255`（fp32 除法）；`zp=round_ties_even(-min/scale)` clamp；`q=clamp(round_ties_even(a/scale)+zp)`（**用除法 a/scale，不是 a*inv**）。→ aq/ascale/azp 逐位匹配。
- **零点校正**：sdot 按有符号解释字节，故 `aqc=aq-128`(i8)，`acc=sdot(aqc,B)+(128-azp)*colsum_B[n]`，colsum_B 打包期预算。整数 acc 与标量 i64 精确累加 0 差。
- **requant 次序**：order0 `float(acc)*(ascale*bs)+bias` 逐位；order1/2 `(acc*ascale)*bs` 7645/30720 不符（max_ulp 512）→ 排除。
- B 打包 [N/4][K/4][16] 交织 + N 向分块（沿用第七轮原型）。

### 19.3 验收（真机 M600 Pro，生产 .so 1.27，ARM 真值由 ort 跑复刻子图取得）

| 形状(M,K,N) | seed×3 | quant aq | ascale/azp | neon acc vs 标量 | requant order0 |
|---|---|---|---|---|---|
| 12,768,2560 (FFN in_proj) | 11/22/33 | 0 差 | 逐位 | 0 差 | **0/30720, ulp0** |
| 12,2560,768 (FFN out_proj) | 11/22/33 | 0 差 | 逐位 | 0 差 | **0/9216, ulp0** |
| 96,2432,192 (/out) | 11/22/33 | 0 差 | 逐位 | 0 差 | **0/18432, ulp0** |
| 24,1920,512 (mid) | 11/22/33 | 0 差 | 逐位 | 0 差 | **0/12288, ulp0** |

分布覆盖全正/全负/近零含零/大离群（±50），azp 横跨 0/126/127/128/129/255。另用真实 in_proj_8 权重（B[768,2560]、bs=0.008687、真实 bias）首测亦 0/30720 逐位。

### 19.4 形状普查与集成前提

- combo 全部 **331 个 MatMulInteger 的 K%4==0、N%16==0**（51 种 (K,N)），K/N 无需尾块；M 为运行时帧数（12/24/48/96 等），集成需补 M 尾块标量回退。
- 集成两条路均逐位：① 整簇替换（含 requant）→ 匹配融合核 order0（已验）；② 仅替整数 GEMM、requant 留给原 Mul/SwooshLFull → float(acc) 天然逐位。in_proj 的 requant 在 SwooshLFull 内，out_proj 在独立 Mul，集成时分别处理。

### 19.5 预期与下一步（待用户拍板集成）

- 预期 **−10~15% encode**（GEMM×~1.3，第七轮系统级估算；6T 下需重测），叠加现有 −24% 后约 −32~35%。
- 集成是周级工作：custom op 注册（量化+pack+sdot+校正+requant）+ 图手术替 287 节点/chunk + M 尾块 + 多线程 + 全 8wav 逐位/token 验收 + 热稳。**本轮只完成判活，未动生产模型/框架。**

**本轮新增**：`crates/xasr-cli/examples/qgemm_align.rs`（std+ort，设备 ARM 真值对齐）；`C:\xasr-target\calib\out\fused\` 下 `qg_ref.py`/`qg_stress.py`/`qg_census.py`、`qg_*.bin`/`qg_ref_*.onnx`；设备 `/data/local/tmp/xasr/qg/`。

## 二十轮｜QGemm 集成测试：逐位红线通过，但性能判死

### 20.1 集成实现（custom op + 1:1 图手术）

- 新增 `crates/xasr-core/src/qgemm.rs`（`QGemmOp`，注册进 `xasr_op_domain()`，`lib.rs` 加 `pub mod qgemm`）。输入 `[A_f32, B_i8(K,N), b_scale, b_zp(=0), bias(可选)]`→`Y_f32`；量化复刻 DQL + pack 缓存（按 B 指针 key，冷启 249 次 miss 后全命中）+ 4×16 sdot + 零点校正 + requant order0 + M 尾块 1×16 + K/N 不整除标量回退。
- 图手术 `qg_surgery.py`：在**生产图 enc_combo.onnx** 上结构匹配 `DQL→MMI→Cast→Mul(requant)→Add(bias)`（+预算 `Mul(ascale,bscale)`）簇，**精确命中 249 个**（=优化图 DynamicQuantizeMatMul 数），1:1 换 `com.xasr.QGemm`（同输入输出拓扑，只换 op_type+domain）。57 FFN in_proj（Cast→SwooshLFull）与 19 MMI2F 自然不匹配被排除。产物 `work_kernel/models/enc_qg.onnx`（4349 节点）。
- **形状壁垒**：load 期 A 秩未知→infer_shape 回退 rank-0→下游 Concat 报 `rank 0 != 3`。解法：手术给每节点写 `rank` 属性（原图 shape_inference 判定，249 全 rank3），infer_shape 据此构造输出秩（末维 K→N，前导符号维），不依赖 A 运行时形状。

### 20.2 两个内核 bug（单算子判活未暴露，整图才现形）

| bug | 现象 | 修复 |
|---|---|---|
| B 加载步长错 | `b1=bp+16` 读成同 N 组相邻 k 块 | 应为 `bp+kstride`（`kstride=kt*16`，相邻 N 组）|
| a 向量未复制 | `vld1q_s8` 读 16 连续 k，lane1+ k 错位 | 应 `vdupq_n_s32(*(p as i32))` 把 4 个 k 复制 4 份（b0 打包 4 n 列×同 4 k）|

修前整图 mean_abs 0.486、tokens=0；修后 **tokens=64 文本正确**。单算子 qgemm_align 用的是 B[N,K] 独立路径，未覆盖生产 B[K,N] 的 gemm_tile 加载，故判活没抓到。

### 20.3 逐位验收：红线通过

- 同二进制同参数 A/B（新 CLI 跑 enc_combo=qgbase vs enc_qg=qg，v4_60）：**encoder 786435/786435 逐位，max_abs=0.0，mean=0.0**。
- **1:1 换 op_type 不扰动整图其余 fp32 Conv/MatMul 累加次序**——第九轮「删节点→漂移」担忧对 1:1 替换不成立（节点数/拓扑不变，custom op 对 ORT 优化器透明）。这是集成架构层面的重要确认。
- 注：旧 `e_c4.bin` 与当前参数基线差 max_abs 3.8（陈旧参考，线程/裁剪不同），不可比；真正基线是 qgbase。

### 20.4 性能：判死（核心结论）

| 配置 | encode | QGemm avg/call | 说明 |
|---|---|---|---|
| 基线 combo@6T | **8115ms** | — | MLAS DQMatMul |
| QGemm@6T | 51017ms | ~4.1ms | par_for 净负收益 |
| QGemm@1T | 33468ms | ~2.0ms | 单线程反而更快 |

- **单线程(33s) < 6 线程(51s)**：`par_for` 每调用加 ~2ms 开销（线程池争用/调度），批次数封顶 6、TILE 64→128 均无效。
- QGemm@1T ≈ MLAS@1T（~2ms/call），**内核单线程效率并不优于 MLAS**；第七轮原型「2× ORT 单线程」是特定形状 (12,768,2560) 的结论，不代表生产分布。
- 根因：生产 encoder 每 chunk **M≈16 小批 + 大量小 N per-head GEMM（48/192/384）**→内存受限；`[N/4][K/4][16]` 布局使 b0..b3 跨 `kt*16` 字节（K=2432 时 29KB）4 路跳读，cache 不友好；MLAS 的 K-major 微面板打包 + 内部高效并行远胜。
- **结论：朴素 sdot QGemm 替换判死**——精度满分但性能回退 6.3×。要胜过 MLAS 需 MLAS 级打包 + 微内核调优 + 并行粒度重设计（周级投入、收益不确定）。**combo+6T（−24.5%）仍是已验证最优配置。**

### 20.5 状态与产物

- 生产模型/框架**未挂载 QGemm**：enc_qg 仅测试模型；`xasr_op_domain()` 多注册一个无用 op 对生产 enc_combo 无副作用（无 QGemm 节点）；qgemm.rs 内 miss/计时 eprintln 仅 QGemm 运行时触发，生产不跑。
- 新增：`crates/xasr-core/src/qgemm.rs`、`examples/optdump.rs`、`C:\xasr-target\calib\out\fused\{qg_prodinspect,qg_optinspect,qg_surgery}.py`、`enc_qg.onnx`、设备 `/data/local/tmp/xasr_qg/`、`e_qg.bin`/`e_qgbase.bin`。
- **待用户拍板**：(a) 放弃 QGemm 路线、定档 combo+6T；或 (b) 投入 MLAS 级内核重写再赌。

## 二十一轮｜MLAS 级内核重写尝试：单线程判活失败，路线判死

用户选 (b)。按方案驱动先做单线程微内核 benchmark 判活（隔离 par_for/图调度），胜过 MLAS 再集成。

### 21.1 K-major 打包 + 基准设施

- 打包改 **K-major `[K/4][N/4][16]`**：同 k 块的 4 个 N 组连续 → b0..b3 落同一 64B cache line、B 顺序流式读（MLAS 思路）。`pack_b`/`PackedB` 改 pub，新增 `gemm_with_packed` 单线程基准入口。
- `qg_bench_gen.py` 生成 12 个生产代表形状（M=16/48/96，含 per-head 小 N 48/192 与大 FFN 768↔2560）的直接 `DynamicQuantizeMatMul` 参考图 + 数据；`examples/qg_bench.rs` 单线程跑我的内核 vs ORT MLAS，逐位校验 + ms/call。

### 21.2 判活结果（真机 M600 Pro，单线程，逐位全对）

| 形状(M,K,N) | ORT MLAS µs | 我的 µs | 倍率 |
|---|---|---|---|
| 16,192,48（per-head） | 358 | 52 | **6.87×** |
| 16,48,192 | 58 | 24 | **2.46×** |
| 16,2432,192 | 1670 | 1730 | 0.97× |
| 16,768,2560（FFN） | 4132 | 19034 | **0.22×** |
| 16,2560,768（FFN） | 4980 | 20740 | **0.24×** |
| 96,768,2560 | 28337 | 65650 | 0.43× |
| **TOTAL** | 68137 | 171380 | **0.40×** |

- **小 N 我赢 2-7×**（MLAS  tiny-GEMM 固定开销大）；**大 N 我输 4-5×**（仅 ~1.65 GMAC/s ≈ A75 sdot 峰值 2%，MLAS ~7.6 GMAC/s）。大 N 是生产 encoder 耗时主体 → 总体 0.40×。
- 二次尝试优化微内核（A 预复制去 vdup 延迟 + 4×16 命名累加器强制寄存器）：**更差（0.28×）**。证明瓶颈非寄存器溢出/ dup 延迟，而是 MLAS 在 tall-skinny（M≈16）GEMM 的面板打包 + 微内核调度（prefetch、Mr/Nr 选择、B 复用）工程远超朴素循环。
- 设备频率漂移使绝对值噪声大（同形状 ORT 4132→5945µs），但**大 N 倍率稳定 0.2-0.25×**，结论稳健。

### 21.3 结论：QGemm 替换路线判死

- 精度满分（二十轮 786435/786435 逐位）但性能无法胜过 MLAS：朴素 sdot 内核小 N 赢、大 N 惨败，净回退。要赢需 MLAS 级微内核重工程（周级+、收益不确定），且 M600 Pro 无 i8mm、sdot 峰值有限。
- **combo+6T（−24.5%）仍是已验证最优配置。** GEMM 本体这块 MLAS 已做得很满，手写赢面低。
- 低置信可选：仅对 per-head 小 N 簇（我赢 2-7×）选择性替换、大 N 留 MLAS 的混合方案——但小 N 单次便宜、收益量级小且受噪声影响，未实测，不推荐优先做。
- **建议转向 combo 公网发布**（换 MODEL_URL + Gitee 分卷 + GitHub asset + 清单；当前 release 重下会 size/sha 校验失败）——这是剩余确定价值所在。
- 生产模型/框架仍未挂载 QGemm；新增 `qg_bench_gen.py`/`examples/qg_bench.rs`/`gemm_opt`/K-major `pack_b` 均为测试设施。

## 第二十二轮：APP 数据管线提速（接入侧，非模型侧）

### 22.1 现状拆解（.track_debug 段级实测）

- 120s 一段：解码 ~6.5s（`c2.android.aac.decoder` 软解，44100Hz/2ch，设备无可用 AAC 硬解）+ 识别 0.19–0.46。
- 两段严格串行（worker 单线程）：识别时解码线程完全空闲，26 分钟一集 = 13 段 × 6.5s ≈ **84s 纯等待**。
- 实测抖动：同模型同 6 线程，rtf 在 0.154–0.463 之间波动（进程长跑后被厂商服务清理、重启后恢复），不是热降频（36℃、2.0GHz）。

### 22.2 两项改动

- `AudioPcm.decodeStream`：整条音轨只建一次 MediaExtractor/MediaCodec 顺序解码，按 segSec 切段回调；消除每段 `seekTo(PREVIOUS_SYNC)` 的重复解码与 13 次解码器创建。Resampler 增加 size/skip/takeTop，扩容改翻倍。
- `SubsJobService`：解码线程（`subs-decode`）+ `ArrayBlockingQueue(2)` 预取，识别线程只消费；异常跨线程回传保持 CanceledRun/PausedRun 语义；`SEG_SEC` 120 → 300。
- 未取 600s：段 600s 需 Java 堆峰值 ~115MB，且暂停最坏等近 2 分钟，两项都不划算。

### 22.3 实测（M600 Pro 真机）

- 段间间隙 **6.5s → ~0**（17:38:57 段结束，17:40:03 下段直接开跑，中间无解码空档）。
- 300s 段 rtf 0.204–0.288（首段偏高是 warmup）。
- P28（825s 音频）整集 212s → RTF 0.257；长集 1560s 推算省 50–68s/集（13→5.2 段）。
- 字幕时间轴连续：P27 297 段 0.8→1183.12s，与该集 1179s 时长吻合。
- 代价：暂停响应从 ≤22s 变 ≤66s（段长决定），批量队列场景可接受。

### 22.4 暂停/恢复回归（真机）

- 点「暂停识别」：46s 内在段末停住（排队 115→116，running 清空），`P29.part.json` 13KB 断点完整，进程存活、无异常。
- 点「继续识别」：从 65.90% 续跑（done 6590→6888），UI 文案「进度和断点都留着，继续就从断点接着跑」一致。
- 注意：暂停会 stopSelf → 恢复时模型重载 3.7s（原有行为，非本轮引入）。
- 恢复后 rtf 0.487/0.416/0.342 偏高；`am force-stop` 重启后同段 rtf 0.182 → 证明是**进程长跑劣化**，与流水线改动无关。重启时温度 38℃ 触发 DeviceProfile 降档，threads=6→4，4 线程仍跑出 0.182，快于长跑 6 线程的 0.42。
- 结论：本轮管线改动未引入暂停/恢复回归；「长跑劣化」独立存在，重启可恢复，是下一个值得解决的大项（潜在 2.3×）。

---

## 第二十三轮：长跑识别性能衰减根因（已定位并修复）

### 23.1 现象

冷启动后连续识别，rtf 从 0.28 台阶式涨到 0.55，重启立回 0.182（约 2.5–3×）。15 点采样（`C:\xasr-target\pipe\decay2.csv`，18:03–18:27）显示：rtf 跳变发生在跨集处（P31 0.20–0.28 → P32/P33 0.42–0.55），native PSS 294→336MB 后回落波动，fd 180–226 无单调，温度恒定 38℃，CPU 未满载。

### 23.2 排除项（逐一证伪）

- **纯内存泄漏**：rtf 与 native 非严格同步，且 `releaseShared()` 重建会话后（18:28，load=4788ms）rtf 仍 0.361 → 不是 ORT arena/会话污染，不需要 `arena_extend_strategy` 或每集重建。
- **热降频**：全程 378–381（38℃），曲线无对应跳变。
- **swap 换出**：`VmSwap` 9.8MB、进程 `SwapPss` 165KB，可忽略。
- **cgroup 降级**：`cpuset:/top-app`、`Cpus_allowed_list: 0-7`、`mWakefulness=Awake`，未降级。
- **短尾段高 rtf**：只是分母小，不代表变慢。

### 23.3 决定性实验：冻结 APP 后同负载跑 CLI

同一 600s 音频（`long600.wav`）、同 4 线程，唯一变量是 APP 是否运行：

| 场景 | 模型加载 | encode | 整轨 rtf |
|---|---|---|---|
| APP 正常运行（18:35） | 10512 ms | 358050 ms | 0.649 |
| `kill -STOP` 冻结 APP（18:41） | 3664 ms | 92491 ms | 0.174 |

连模型加载都快 3×。**慢的不是 APP 进程本身，而是整机算力被 APP 自己占掉了。**

### 23.4 机制

- APP 的 cpuset 只有 `top-app` 的 cpu0-7（8 核），12 核机剩 4 核用不上。
- 8 核内同时挤：识别 4–6 线程、软解 `subs-decode`（重采样）、WebView 沙盒 1.25 核、RenderThread 0.5 核、`mali-cmar`、下载线程。
- 实测进程总占用 3.26 核，识别只分到 ~2.3 核（应 4 核满），且同簇 L2/内存带宽共享使单核效率下降。
- 系统侧 loadavg 28（12 核）、swap 已用 1.1GB（ZRAM），进一步反压。

即长跑不是"进程越跑越脏"，而是 **并发结构让识别长期拿不到核**。

### 23.5 修复（v1.1.9，两项，Java 侧）

1. `SubsJobService`：`subs-decode` 线程进入即 `Process.setThreadPriority(THREAD_PRIORITY_BACKGROUND)`，队列深度 2→1，识别优先。
2. `DeviceProfile`：high 档识别线程 `min(6, cores/2)` → `min(4, cores/2)`（12 核机 6→4）。CLI 独占时 6 线程略优，但 APP 内 4 线程实测优 20–33%。

### 23.6 实测（M600 Pro，23 分钟 19 点，`C:\xasr-target\pipe\fix1.csv`）

- rtf 稳定 **0.137–0.195**（均值 0.168），无台阶、无衰减。
- native PSS 294–308MB **不涨**（改造前 294→336 后波动）。
- 温度 35.9–37.4℃，未触降档；识别有效核 4.0–5.0。
- 对照改造前同一时长：0.28→0.55（均值 ~0.42）。**净收益 2.4×**，且内存曲线变平。

### 23.7 亮屏 / 熄屏对照（实测，19:24–19:29）

- 同进程同集：**亮屏 300s 段 rtf 0.298**，熄屏立刻回 **0.168**（1.77×）。
- 熄屏时 cpuset 由 `top-app` 落 `foreground`，但 cpulist 仍是 0-7，没降核 → 差异来自 WebView 沙盒/RenderThread/mali 渲染。
- 所以「识别期间停渲染」实测价值约 1.7×，远高于此前估算的 24% 算力占比。

### 23.8 「取消识别」回归（真机，19:24）

- 点「取消识别」→ 确认弹窗「已经识别出来的部分和断点都留着，下次点『缓存』从断点接着跑」→ 确认。
- 响应：1s 内 native 打 `rust: aborted json=2ch partial=0`、`engine=rust segs=0`，**段内立即中止**（不等 50s 段跑完），部分结果整段丢弃不脏写。
- 状态：总数 329→328、识别中由 P47 换 P48、排队 97→96、已完成 231 不变；`BV1ReshzoEgG-47.part.json` 19120B **保留**（断点续跑用）。
- 无 crash / 无 sherpa 回退 / pid 26392 不变；下一集 P48 在 3s 内开始（decode → asr），rtf 正常。
- 注意：取消后 P47 是**移出队列**而非回到排队，想续跑要手动点该视频的「缓存」——与弹窗文案一致。

### 23.9 后续可选（未实施）

- 识别期间停 WebView 渲染：实测收益 1.77×（见 23.7），需动 UI 架构。
- CPU 绑核：识别绑 cpu4-7、解码/渲染绑 cpu0-3，需先读清 M600 Pro 簇拓扑。
- 更长时间（60min+）平台期验证。

---

## 第二十四轮：combo vs combo+LayoutChain（ly）端到端复核

### 24.1 精度（真机，v4_60.wav，6 线程，tail-pad 2.1）

| 项 | 结果 |
|---|---|
| encoder dump（786,435 个 f32） | `max_abs = 0`，diff_count = **0** |
| tokens.json sha256 | 两包**完全相同** |

### 24.2 性能（8 对交替，同 wav 同线程，配对比）

| 轮 | combo encode | ly encode | Δ |
|---|---|---|---|
| 1 | 8239 ms | （adb 故障） | — |
| 2 | 6655 ms | 8289 ms | +1634 |
| 3 | 8189 | 7268 | −921 |
| 4 | 8021 | 7269 | −752 |
| 5 | 7841 | 8158 | +317 |
| 6 | 7144 | 8011 | +867 |
| 7 | 8289 | 8273 | −16 |
| 8 | 8236 | 8343 | +107 |

- combo 中位 8130ms，ly 中位 8158ms；配对差中位 **+107ms（+1.3%）**，抖动 ±10%。
- 首轮单测 combo 8341ms vs ly 7926ms（−5%），但后续不重复。
- **结论：LayoutChain 的 op 级 1.5% 收益在端到端不可分辨**（与该包 README 的预判一致）。要证实只能做 op 级 profile 或把样本拉到 30+ 对，端到端墙钟没有判据。

### 24.3 判定

- 精度：完全等价（逐位 0）。
- 性能：无可测差异。是否上线 ly 包只取决于「要不要那点理论 op 级收益」，不构成上线理由；现役 combo 可继续用。

### 24.4 附注

- 测量期间对 APP 做 `kill -STOP` 以独占 CPU，系统 watchdog 回收了原进程（pid 26392 → 30306），队列自动从断点续跑，`P56` 进度保留，无数据损失。后续做同类测量建议先暂停识别服务，而不是冻结进程。
