# 模型包与算子

本文件回答：**哪个包能上手机、它需要哪些自定义算子、怎么校验、加载失败怎么排查。**

> **2026-12-03 目录变更**：仓库内只保留当前生产模型 `models/xasr-3840ms-int8`
> （encoder 155,861,262 B / decoder 11,309,085 B / joiner 2,581,488 B / tokens 58,806 B，
> T=397、decode_chunk_len=384）。该目录**不进 git**，权重由 GitHub Release 资产分发，
> 文档里的 SHA256 用于和发布的 zip 对齐。
> 原先的 `models_1920/`、`models_1920_int8*/`（fp32 基准与 4 个 1920 变体）、`work_kernel/`、
> `datasets/` 已移出仓库到相邻目录 `_xasr_archive_20261203/`；**下文表格里的旧路径均为历史记录，
> 不再对应磁盘现状**，需要复跑那批实验时把目录搬回来即可。

模型权重不进 git（见 `.gitignore`），以目录 + 清单的方式管理。生成/校验清单：

```powershell
pwsh scripts/models_manifest.ps1            # 写入 docs/models_manifest.json
pwsh scripts/models_manifest.ps1 -Verify    # 按清单校验现有文件
pwsh scripts/models_manifest.ps1 -Markdown  # 打印可粘贴的 Markdown 表格
```

---

## 一、包清单


| 包目录                                    | 用途                         | encoder       | 自定义算子                        | 能否上手机          |
| -------------------------------------- | -------------------------- | ------------- | ---------------------------- | -------------- |
| `models_1920/eval_dir`                 | fp32 基准，用于精度裁决（单线程出真值）     | 592,958,528 B | 无                            | 不建议（内存 700MB+） |
| `models_1920_int8/sim`                 | base：1920ms 混合精度 + onnxsim | 154,636,721 B | 无                            | 可以，历史基线        |
| `models_1920_int8_swoosh_combo/sim`    | **当前生产候选**                 | 154,557,340 B | Swoosh ×65                   | 可以，`-24%`      |
| `models_1920_int8_swoosh_combo_ly/sim` | combo + 布局链 76 条           | 154,560,333 B | Swoosh ×65 + LayoutChain ×76 | 等价，收益在噪声内      |


四个 int8 包的 `decoder.onnx`、`joiner.onnx`、`tokens.txt` 完全相同；差异只在 encoder。
fp32 包的 `joiner.onnx` 不同（10.3MB vs 2.6MB），不可混用。

### SHA256


| 文件                                               | 大小          | SHA256                                                             |
| ------------------------------------------------ | ----------- | ------------------------------------------------------------------ |
| `models_1920/eval_dir/encoder.onnx`              | 592,958,528 | `4b631cb46ae8d9210e84887d71970bc149eddd49b7bc59a32dba57bc229c9bc5` |
| `models_1920/eval_dir/decoder.onnx`              | 11,309,084  | `3658368d274a5d5fd39a7ac20c46bed0ad9cfea1f0feddef30d5d89797c1f499` |
| `models_1920/eval_dir/joiner.onnx`               | 10,260,467  | `03781c98165a2385024c9cecdd2b6b13310d81db23a62c7da420782c2915cf81` |
| `models_1920_int8/sim/encoder.onnx`              | 154,636,721 | `318f201f75b6bd8aec7e6df61ef3a39d54b9942a7d32862d06e5d050faedc141` |
| `models_1920_int8_swoosh_combo/sim/encoder.onnx` | 154,557,340 | `874c94b418c9855f2611a9cc700c7ec98678546bbacb183661c609168ce7c9ec` |
| `..._combo_ly/sim/encoder.onnx`                  | 154,560,333 | `ed0c730e4d63bf8a3bcf89957d38da3f371cbdda52cb073c780bedab1f347d19` |
| 所有 int8 包的 `decoder.onnx`                        | 11,309,084  | `3658368d274a5d5fd39a7ac20c46bed0ad9cfea1f0feddef30d5d89797c1f499` |
| 所有 int8 包的 `joiner.onnx`                         | 2,581,422   | `c0815405d1721f5b4e54998d1d12fb1bb3543639d830ce350edbc00c930b61f8` |
| 所有包的 `tokens.txt`                                | 58,806      | `b818a60878b9aae978cbb8ad594acbd403d76d1af2e31ef4197c84e2dbdba27c` |


---

## 二、自定义算子与包


| 算子                         | 所属 feature | 包          | 节点数   | 作用                                             |
| -------------------------- | ---------- | ---------- | ----- | ---------------------------------------------- |
| `SwooshPre` / `SwooshPost` | `swoosh`   | combo / ly | 4 + 4 | conv 段廉价算术融合，Exp/Log 保留 ORT 原核保逐位              |
| `SwooshLFull`              | `swoosh`   | combo / ly | 57    | FFN 单 pass 融合（含反量化广播）                          |
| `LayoutChain`              | `layout`   | ly         | 76    | `Reshape→Transpose` / `Transpose→Reshape` 单趟拷贝 |
| `EwChain`                  | `ewchain`  | 无          | —     | 元素级链融合，已判死，仅留实验                                |
| `QGemm`                    | `qgemm`    | 无          | —     | 自定义 int8 GEMM，已判死，仅留实验                         |


**挂载前提：模型里的算子必须在运行时注册，且 feature 必须打开。**

```text
combo     → 需要 swoosh
combo_ly  → 需要 swoosh + layout
base      → 不需要任何自定义算子
```

默认构建全开；要裁剪生产包：

```powershell
cargo build --release -p xasr-jni `
  --no-default-features --features swoosh,layout
```

> `xasr-core` 的 feature 会透传到 `xasr-kernels`。关掉未使用的 feature 会减小二进制，
> 但**加载引用该算子的模型会直接报 not implemented**——模型和算子必须同版本发布。

---

## 三、加载规则

1. **文件名优先级**：`encoder.onnx / decoder.onnx / joiner.onnx / tokens.txt` 优先；
  找不到时回退 `encoder-epoch-99-avg-1.int8.onnx` 这一套线上命名。
2. **单文件自包含**：所有生产包均无 `external data`，直接单文件加载。
3. **ORT 版本**：运行时 `load-dynamic` 加载 1.27 精简 `libonnxruntime.so`（约 27.9MB）。
  该 `.so` 是 stripped 构建，**不能做 op profiling**；取证需换官方全量 1.32 `.so`。
4. **算子域注册**：走 `xasr-core::encoder::open_session_tuned()`（内部调用
  `xasr_op_domain()`）；CLI、JNI、`track` 子命令共用这一条路径。
5. **线程**：`--threads auto` 走 `device.rs` 规则；显式值原样透传。

---

## 四、失败排查表


| 现象                                                   | 原因                                      | 处理                                                             |
| ---------------------------------------------------- | --------------------------------------- | -------------------------------------------------------------- |
| `not implemented` / 找不到 `com.xasr` 算子                | 运行时未注册域，或 feature 没开                    | 走 `open_session_tuned`；确认 feature 覆盖包内算子                       |
| `MatMulInteger [ShapeInferenceError] wrong rank (0)` | 融合后 custom op 输出形状为空                    | 图手术补**符号秩 value_info**（秩 3、各维独立符号名），见 `tools/hint_symbolic.py` |
| 标准 sherpa AAR 加载失败                                   | `sherpa-onnx-2.0.1.aar` 不含 `com.xasr` 域 | 改用 `libxasr_jni.so`，或自编 sherpa 注册该域                            |
| 模型校验失败 / 下载后重装失败                                     | 清单 size/sha 与公网包不一致                     | 重新发版：MODEL_URL + Gitee 分卷 + 清单三处同步                             |
| encoder 输出与基线差 0.01 量级                               | 图结构变化改变 ORT fp32 累加次序                   | 不要删节点；用 1:1 替换，或接受非逐位并跑多语句 CER                                 |
| 线程数改变导致文本变化                                          | ORT 输出本身对线程/缓冲布局敏感                      | 固定线程档位后再做逐位比较；跨线程只比 CER                                        |


---

模型如何进入 App、release 包如何发版，见 `[ROADMAP.md](./ROADMAP.md)` 的 P0 项；验收口径见 `[ACCEPTANCE.md](./ACCEPTANCE.md)`。