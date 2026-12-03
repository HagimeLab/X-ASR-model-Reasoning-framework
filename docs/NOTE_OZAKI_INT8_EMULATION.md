# 笔记：Ozaki II / "FP64 Is All You Want, INT8 Is All You Need"（ETH, arXiv 2609.37693）

> 缘起：抖音图文「研究人员让 FP64 运算速度提升 83 倍，而没有使用 FP64」。
> 目标问题：这篇能不能让 X-ASR 加速推理框架"有所提升"。
> 判决（先给结论）：**不能直接提速本框架。** 它是一篇 GPU 高精度 GEMM 仿真论文，
> 83× 来自 Blackwell 上 FP64 被砍、FP4 张量核暴涨的硬件比值，不是算法红利；
> 在 ARM 端侧，int8:fp32 的比值只有 2~4×，撑不起 16~59 次低精度 GEMM 的代价。
> 可借的是它的**成本模型与精度预算方法**，不是它的 kernel。

---

## 一、论文做了什么

| 项 | 内容 |
|---|---|
| 作者 | Pratyai Mazumder、Alexandru Calotoiu、Torsten Hoefler（ETH Zürich，SPCL） |
| 时间 | arXiv v1，2026-09-29；cs.DC，12 页 |
| 核心 | 把 Ozaki II（用 INT8 模运算残差 + CRT 还原 FP64 矩阵乘）从"逐格式手搓"变成**一个组合优化问题**：给定格式/累加器/内维 K，求使低精度 GEMM 次数 Q 最少的模数集合与 split 形式 |
| 产出 | INT8 方案 Q=16（已达计数下界）、FP8/FP6（E4M3/E2M3）Q=30（此前最好 42）、FP4（E2M1）Q=59；并给出下界证明（K=2¹⁴ 时 FP4 不可能 <59） |
| 实测 | B200 / B300 / RTX PRO 6000 三卡，INT8/FP8/FP4 全部快于原生 FP64，B300 上 **最高 83×** |

它解决的现实问题很具体：NVIDIA/AMD 为了给 AI 让路，把 FP64 单元砍成了"合规摆设"
（Blackwell B300 连 INT8 速率都被降；Rubin 干脆只报"仿真后的" FP64 数字），
而 HPC/科学计算仍要 53 bit 精确度。于是用"很多次极快低精度 GEMM"换"一次极慢（或不存在）的高精度 GEMM"。

**关键认知：这是"精度换不到的硬件，用次数换回来"，前提是单次低精度 GEMM 便宜到离谱。**

---

## 二、83× 的来历（也是它搬不过来的原因）

\[
S=\frac{T_{\text{native FP64}}}{T_{\text{emulated}}}
=\frac{Q\cdot t_{\text{low-precision GEMM}}+t_{\text{reduce/epilogue}}}{t_{\text{FP64 GEMM}}}
\]

Blackwell 上 FP64 稠密约 1.3 TFLOPS 量级，FP4 稠密是数千 TFLOPS 量级，
比值约三个数量级；于是即使付 59 次 FP4 GEMM，仍然净赚 83×。

端侧 ARM 的同一笔账：

| 平台 | fp32 单元 | int8 单元 | 比值 | 能负担的 GEMM 次数 |
|---|---|---:|---:|---:|
| Blackwell B300 | 1.3 TFLOPS | FP4 数千 TFLOPS | ~1000× | 16 / 30 / 59 都值 |
| Cortex-A7x + dotprod（M600 Pro 一类，无 i8mm） | NEON FMA ~8 MAC/cycle | SDOT ~32 MAC/cycle | **~2~4×** | **最多 3 次** |
| 有 i8mm 的新核（未验证机型） | 同上 | SMMLA ~8× | ~4~8× | 3 次，勉强 4~6 次 |

也就是说：**端侧"低精度红利"的预算只有 2~4 倍，而这笔预算早就在生产配置里花掉了**
（MatMul int8 换来的就是这 2~4×，见 `docs/PERF_BOUNDARY.md` 附：1920ms 全 int8 → 混合精度 9.0×→9.4× 之外的那 2×）。

再叠加一条本地已证实的成本：论文自己在 §VIII-A 承认——
\[
\frac{\text{GEMM 之外的搬运}}{\text{GEMM}} = \Theta\!\left(\frac{|\mathcal M|}{Q}\left(\frac1M+\frac1N+\frac1K\right)\right)
\]
只在渐近意义下趋于 0；K 小、输出宽、带宽紧时，方案的高 Q 反而更慢。
本框架的 QGemm 实测（`docs/EXPERIMENTS.md`：大 N 0.4×、in_proj 形状 0.33~0.82×）
正是这句话的端侧版本：**搬运和打包吃掉全部收益**。

---

## 三、拆解它的数值契约（这部分值得学）

论文能成立靠三个可验证约束，写成我们的语言就是三条断言：

1. **还原窗口**：\(P_{\mathcal M} > 2 K B_A B_B\)。—— 模数乘积必须盖住累加可能达到的整数范围，否则 CRT 还原有歧义。
2. **累加容量**：\(K\sum_{k\in G}\rho_k^A\rho_k^B \le \Lambda\)（INT32 时 \(\Lambda=2^{31}-1\)）。
   —— 这就是我们 QGemm 里"整数累加与 i64 精确值零差"的通用形式；顺带解释了为什么 per-tensor u8（ρ≤127）在 K≤2560 时绝不会溢出。
3. **组合次序**：epilogue 先 reduce 还是先 combine，会改变 \(K_{\max}\)（\(\kappa_{rec},\kappa_{acc},\kappa_{com}\) 取最小）。

由此得到每个方案的 \(K_{\max}\)：INT8 方案在 K=2¹⁴ 时 \(K_{\max}=151\,647\)（模数取到 239，半径 119）。
**"精度预算 → 最少低精度 GEMM 次数 → 可支持的最大 K"**，是一条可以预先证明的因果链，
而不是"先量化跑一遍，再看 CER 掉没掉"。

这条链对我们最直接的价值：目前"MatMul 量化、Conv 留 fp32"是实验试出来的（11-15/16 轮），
没有任何形式化依据说明为什么卷积不能量化、要几个 slice 才能量化而不动 CER。论文给了这个算式的模板。

---

## 四、唯一值得试的实验（可证伪，先算账）

**假设 H**：Conv 用 2-slice int8（A=A_hi+A_lo，3 次 sdot GEMM，丢 lo×lo 项）可替代 fp32 Conv，
encoder 输出 ≤1 ULP，encode 墙钟 ≤0.95×。

先算账，不先写代码：

| 项 | 数 |
|---|---|
| 2-slice 的等效精度 | 每操作数 ~16 bit 尾数，积 ~16 bit；**是 bf16/fp16 级，不是 fp32** |
| 要 fp32 等价（24 bit） | 3 slice、6 次 GEMM（三角项）→ 需 int8:fp32 ≥6× |
| 端侧实际比值 | 2~4× → 6 次 GEMM = **净亏 1.5~3×** |
| 现有反证 | 全 int8 版 ConvInteger 是拖累（11-15 轮）；QGemm 自写 sdot 内核 0.16~0.4× MLAS（11-22/25 轮） |

**Kill criteria（满足任一即判死，不再投入）**：
1. 目标形状上自写 int8 conv 相对 ORT fp32 Conv 实测 <3×（3 次 GEMM 的盈亏线）；
2. 2-slice 输出与 fp32 真值 >1 ULP 的帧占比 >0.1%（对应 CER 回归的容忍量级）；
3. 需要改 App 侧 JNI 契约或破坏 115 状态逐位回填。

预期：**大概率死于第 1 条**。真正有 i8mm 的机型（8 核、未验证设备矩阵，见 EXPERIMENTS §五）
才有 4~8× 的余量，那是"换设备再议"的事，不是框架改动。

> **2026-12-02 已上机，第 1 条确认命中（见 §七）：** ORT 自家 MLAS int8 在这 5 个形状上只有 fp32 的 0.68×，
> 我们自写 sdot 0.71×——不是"3× 不够"，是"1× 都没有"。本路线判死。

---

## 五、不做什么

- **不引 CRT / 多模数 / limb 分解**：那是为 53 bit 精确度设计的，我们的精度目标是 CER，不是位精确；多模数会带来 |M| 倍的 reduce 与 epilogue 搬运，正是端侧最贵的东西。
- **不改框架层**：论文的 reduce/epilogue/reconstruct 都是显存带宽活，端侧只会更贵；PERF_BOUNDARY 的结论不变。
- **不指望"少算几次 GEMM"**：论文的 Q 最小化只在 GEMM 占绝对主导时等于时间最小；我们的 encoder 是带宽受限（2→4 线程 1.17×，6 线程饱和）。

---

## 六、可以留下的三条结论（写进方法论，不写进代码）

1. **低精度红利 = 硬件比值**，不是算法。GPU 是 ~1000×，端侧是 2~4×；任何"用 N 次低精度换 1 次高精度"的方案，先问 N 与这个比值。
2. **精度预算可以形式化**：目标有效位数 → 每操作数 slice 数 → GEMM 次数 → \(K_{\max}\)；这比"逐算子试 CER"更快筛掉不可能的方案。
3. **数值契约要逐调用成立**：cuBLAS 的 ADP 做法（分析输入 → 选参数 → 不划算就回退原生）与我们"逐位契约 + 形状限定重验"是同一种工程纪律；论文 §VIII-D/E 还提示：精确性可能依赖未文档化的累加行为、偏斜行上可能比原生更差——这正是 EXPERIMENTS 经验 5（ORT 输出随线程/图结构变化）的外部印证。

---

## 七、上机实测（2026-12-02，M600 Pro / Android 11，单线程）

第四节那个"先算账"，已经上机跑完。结论先行：**kill criteria 第 1 条命中，2-slice 方案判死，而且死得比预期更彻底——
这台机上连"1 次 int8 GEMM 比 1 次 fp32 GEMM 快"都不成立。**

### 7.1 Conv 家族盘点（`tools/conv_census.py`）

encoder 的 Conv 只有 82 个，MAC 分布极不对称：

| 类型 | 节点数 | MACs | 占比 |
|---|---:|---:|---:|
| pointwise 1×1（可 GEMM） | 2 | 179.3 M | 64.3% |
| im2col 3×3（可 GEMM） | 3 | 79.6 M | 28.6% |
| depthwise（GEMM 表达不了） | 77 | 19.8 M | 7.1% |

可 GEMM 表达的只有 **5 个节点、92.9% 的 Conv MAC**，且就 5 个形状：

| M,K,N | 类型 | MACs |
|---|---|---:|
| 1824,128,384 | pointwise | 89.7 M |
| 1824,384,128 | pointwise | 89.7 M |
| 1881,288,128 | im2col 3×3 | 69.3 M |
| 3939,72,32 | im2col 3×3 | 9.1 M |
| 16240,9,8 | im2col 3×3 | 1.2 M |

**深度残差里 77 个 depthwise 占 7.1% MAC，sdot 帮不上忙**——这也是"Conv 留 fp32"一开始就对的一半原因。

### 7.2 三方可比（同形状、同数据、单线程、40 次取均值）

`qg_bench <dir> <ort.so> 40 f32` 与 `... 40 dq`（`ref_f32.onnx` 为 `A@W+bias` 纯 fp32 MatMul）：

| shape(M,K,N) | ORT fp32 | ORT int8 (DQMatMul) | 我们 sdot | int8/fp32（库） | int8/fp32（我们） |
|---|---:|---:|---:|---:|---:|
| 1824,128,384 | 16.05 ms | 10.34 ms | 12.10 ms | **0.64×** | 1.19× |
| 1824,384,128 | 16.04 ms | 9.60 ms | 25.32 ms | **0.60×** | 0.65× |
| 1881,288,128 | 12.26 ms | 7.76 ms | 19.31 ms | **0.63×** | 0.64× |
| 3939,72,32 | 1.77 ms | 2.18 ms | 5.66 ms | **0.81×** | 0.31× |
| 16240,9,8 | 0.40 ms | 1.92 ms | 2.88 ms | **0.21×** | 0.14× |
| **合计** | **46.5 ms** | **31.8 ms** | **65.9 ms** | **0.68×** | **0.71×** |

**读法**：连 ORT 自己调优过的 MLAS int8 内核，在这 5 个形状上也只有 fp32 的 **0.68×**；
我们自写 sdot 是 0.71×。于是 2-slice（3 次 GEMM）的代价是
\(3\times 0.68 \approx 2.0\) 个 fp32 的时间，**净亏一倍**；要想不亏，int8/fp32 得 ≥3×，
差了一个数量级。

### 7.3 为什么反直觉：这些形状是带宽受限，不是乘加受限

按实测反推算力（单线程）：

| shape | fp32 | int8（库） | sdot 峰值参考 | 内核利用率 |
|---|---:|---:|---:|---:|
| 1824,128,384 | 11.2 GFLOP/s | 8.7 GMAC/s | ~64 GMAC/s | **~14%** |
| 1881,288,128 | 11.3 GFLOP/s | 8.9 GMAC/s | ~64 GMAC/s | **~14%** |

int8 省的只是乘加，救不了"把 1824×384 的 fp32 输出写回去"这件事：
\(K\) 只有 128~288，每行算术强度 \(2K/(4+4)\) 个 MAC/byte 太低。
这正是论文 §VIII-A 那条式子的端侧实例——**GEMM 数量不等于时间，搬运才是**。
换句话说：论文的"多算几次低精度"在 GPU 上成立，因为那里 GEMM 占 75%~99%；
这里恰好相反。

### 7.4 顺手证到的一件事：逐位契约确实是形状限定的

`dq` 模式下 `bit_exact` 在这批形状上是 33/700416、6/233472 这一量级（≈0），
与 11-22 轮 in_proj 形状 12/12 ulp0 并不矛盾——`qgemm.rs` 头部那句"形状限定"的警告是有实测支撑的：
**采用前必须在目标形状+真实数据上重验**，不能拿 in_proj 的 ulp0 当通行证。

### 7.5 什么情况下这个判决会翻转

| 条件 | 为何会翻转 |
|---|---|
| 有 i8mm 的机型（SMMLA，未验证） | int8 峰值抬到 8× 量级，且这些核的写回带宽更高 |
| 形状变成 \(K\ge1024\) 的计算受限 GEMM | 算术强度够，低精度峰值才能兑现（本机 K 最大 384） |
| 把 5 个 Conv 与前后 elementwise 融合、输出不出内存 | 消掉 7.3 的写回瓶颈——但那是图融合的活，与 Ozaki 无关 |

三条都不在"框架层"里，也不在 Canary 期。**结论：这条路线到此为止，不再投入。**

### 7.6 复现

```powershell
# 1. 盘点 Conv 家族，拿到 5 个 GEMM 形状
python tools/conv_census.py models_1920_int8_swoosh_combo/sim/encoder.onnx --top 12
# 2. 生成数据（--fp32 额外产出 ref_f32.onnx）
python tools/qg_bench_gen.py %TEMP%\conv_ratio --fp32 1824,128,384 1824,384,128 1881,288,128 3939,72,32 16240,9,8
# 3. 编 + 推 + 跑
cargo build --release --target aarch64-linux-android -p xasr-cli --example qg_bench
adb push C:/xasr-target/aarch64-linux-android/release/examples/qg_bench /data/local/tmp/xasr/qg_bench_f32
adb push %TEMP%\conv_ratio\. /data/local/tmp/xasr/conv/
adb shell "cd /data/local/tmp/xasr && ./qg_bench_f32 /data/local/tmp/xasr/conv /data/local/tmp/xasr/libonnxruntime.so 40 f32"
adb shell "cd /data/local/tmp/xasr && ./qg_bench_f32 /data/local/tmp/xasr/conv /data/local/tmp/xasr/libonnxruntime.so 40 dq"
```

> 口径说明：用"同形状纯 fp32 MatMul"代替"真实 fp32 Conv"，是为了把问题隔离到数值单元本身
> （conv 若改写成 GEMM，最好也就拿到 MLAS SGEMM）；真实 Conv 还要付 im2col/depthwise 的账，
> 只会让 int8 侧更难看，不会让它翻盘。

---

## 八、出处

- 论文：arXiv:2609.37693，*FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have*（HTML 全文含 Table I 的 Q 值、§III-C 三约束、§VIII 局限）
- 同组前作：arXiv:2609.09095 *Ozaki 2.5*（FP8 上 ≈8× native）
- 工业界同路线：NVIDIA cuBLAS 13.4.2 的 Ozaki-II / 2M（GB200 NVL72 上 DGEMM 5.5×）
- 中文二手解读：微博「斌叔OKmath」2026-12-02（83× 说法即出自此处，与论文 B300 数字一致）
