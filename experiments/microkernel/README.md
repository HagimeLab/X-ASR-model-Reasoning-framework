# xkernel — 手写 int8 GEMM 微内核 spike

回答一个问题：**完全甩掉 ORT、手写 ARMv8.2 `dotprod` 内核，能跑到多少 GMAC/s？**

背景数字来自 `docs/PERF_BUDGET.md`：combo 包一个 12 s 音频 = 3 个 chunk，
每 chunk **6.61 GMAC**、x86 上 **118.8 ms**（55.7 GMAC/s），M600 Pro 手机端到端
**410 ms/chunk**（16 GMAC/s）。GEMM 占 MAC 的 25.6%，真实形状都很“瘦”：
M=24/48、K=512~2560、N=512~2560。

## 这个 spike 做到了什么

- 4(M)×16(N) tile 的 int8×int8→int32 内核，每个 K4 组 16 条 `SDOT`，
  B 侧预打包成 `bp[(t*KG_MAX+g)*16+lane]`，一个 u32 就是该列 4 个 k 字节。
- `no_std` + `no_main` + 静态链接，**不依赖 NDK、不依赖 libc、不依赖 ORT**：
  产物是不到 30 KB 的 static ELF（BSS 里 14 MB 缓冲，不占文件体积），
  `adb push` 到 `/data/local/tmp` 就能跑。
- `vdotq_s32` 在 stable Rust 上仍是 unstable（`stdarch_neon_dotprod`），
  所以 SDOT 走 inline asm；助记符是 `sdot`（不是 `vdot`），且汇编器需要
  `-C target-feature=+dotprod` 才认。
- 三级自检：朴素标量 → 打包标量（校验打包/索引）→ asm 内核（校验 SDOT 本身）。

## 构建

rustup 自带的 `rust-lld` 就能链接 aarch64 静态可执行，不需要 NDK：

```powershell
$lld = "$env:USERPROFILE\.rustup\toolchains\stable-x86_64-pc-windows-gnu\lib\rustlib\x86_64-pc-windows-gnu\bin\rust-lld.exe"
$env:RUSTFLAGS = "-C target-feature=+dotprod -C relocation-model=static -C strip=symbols " +
                 "-C linker=$lld -C link-arg=-nostdlib -C link-arg=-static -C link-arg=-no-pie"
cargo build --release --target aarch64-linux-android
```

Linux 宿主把 `$lld` 换成对应 toolchain 里的 `rust-lld` 即可（路径同理）。

主机侧（只校验打包逻辑，跑标量）：

```bash
cargo run --release
```

## 在真机上跑

```bash
adb push target/aarch64-linux-android/release/xkernel /data/local/tmp/
adb shell "chmod 755 /data/local/tmp/xkernel && /data/local/tmp/xkernel"
```

输出的 `selftest asm-vdot: OK` 表示 asm 内核与标量参考**逐位一致**。
随后依次打印：真实形状合计、大 N 扫描（M=48，N 512→16384）、M 扫描（K=512，N=8192）、
32 MiB 顺序读带宽。

### 和 ORT 对照

同形状的 ORT 参考用 `crates/xasr-cli/examples/mlas_bench.rs`（`MatMulInteger`，支持
`--threads`），模型是两个 Python 脚本生成的 110 字节最小图：

```bash
python experiments/microkernel/data/gen_mmi.py     # 产出 mmi.onnx
cargo build --release -p xasr-cli --example mlas_bench --target aarch64-linux-android
adb push target/aarch64-linux-android/release/examples/mlas_bench /data/local/tmp/
adb push experiments/microkernel/data/mmi.onnx /data/local/tmp/
adb shell "cd /data/local/tmp && ORT_DYLIB_PATH=./libonnxruntime.so ./mlas_bench --model mmi.onnx --threads 4"
```

注意：`MatMulInteger` 只是形状参考，生产模型走的是 `DynamicQuantizeMatMul`，
两者的 B 侧打包策略不同；对照看的是**量级与曲线形状**，不是逐位等价。

也可以在 x86 上用 qemu-user 做正确性验证（性能数字无意义）：

```bash
qemu-aarch64-static -cpu max ./xkernel
```

## 已知状态

- 主机（x86）：`selftest packed-scalar: OK`。
- qemu-user（`-cpu max`，ARMv8.2 dotprod 模拟）：`selftest asm-vdot: OK`，
  但算力只有 ~1.5 GMAC/s，这是模拟器开销，**不能当性能结论**。
- 真机：Kirin 990（Mate 30 Pro，A76×2@2.86 + A76×2@2.36 + A55×4）实测已完成，见下节。
- 还没做：`i8mm` 的 SMMLA 变体（该机不支持 i8mm，实测 `cpuinfo i8mm: no`）、
  per-row/per-col scale 的融合 epilogue、多线程按行切分。

## 真机实测：Kirin 990（2026-12-04）

### xkernel，单线程，无 ORT

| 场景 | shape | GMAC/s |
|---|---|---:|
| 真实形状合计（7 个） | M=24/48, K=512~2560, N=512~1920 | **37.5** |
| 大 N 扫描 | m48 k512 n512 | 41.5 |
| | m48 k512 n2048 | 41.2 |
| | m48 k512 n8192 | 38.6 |
| | m48 k512 n16384 | 38.0 |
| | m48 k2560 n16384 | 42.6 |
| M 扫描 | m48 k512 n8192 | 39.1 |
| | m24 k512 n8192 | 38.0 |
| | m8 k512 n8192 | 33.7 |
| | m4 k512 n8192 | 29.3 |
| | m2 k512 n8192 | 20.5 |
| | m1 k512 n8192 | 10.4 |

纯顺序读带宽（32 MiB，单线程）**9.9 GB/s**。

### ORT `MatMulInteger`，同形状（`crates/xasr-cli/examples/mlas_bench.rs`）

| shape | 1 线程 | 2 线程 | 4 线程 |
|---|---:|---:|---:|
| m48 k512 n512 | 34.8 | 52.5 | **89.8** |
| m48 k512 n2048 | 30.8 | 56.6 | **91.7** |
| m48 k512 n8192 | 24.4 | 37.7 | **62.2** |
| m48 k512 n16384 | 28.2 | 40.2 | **67.6** |
| m24 k512 n8192 | 22.8 | 33.4 | **50.0** |
| m8 k512 n8192 | 7.2 | 15.8 | 16.9 |
| m4 k512 n8192 | 5.6 | 5.8 | 7.6 |
| m2 k512 n8192 | 3.0 | 3.7 | 3.0 |
| m1 k512 n8192 | 1.5 | 1.5 | 1.9 |

### 三条结论

1. **大 N 不受带宽限制。** 算术强度 AI ≈ M（每个 MAC 读 1 字节 B），roofline 平衡点
   `42 / 9.9 ≈ 4.2`。真实形状 M=24~48 时 AI 是平衡点的 6~11 倍，N 从 512 涨到 16384
   GMAC/s 只从 41.5 掉到 38.0（−8%）。带宽一侧只在 M≤2 时才露出：M=1 实测 10.4 GMAC/s，
   正好等于 `9.9 GB/s × 1 MAC/byte`。
2. **单线程内核已到 A76 峰值的 46%。** A76 每周期 2 条 `SDOT`（32 MAC/cycle）×2.86 GHz
   ≈ 91.5 GMAC/s 理论值，实测 42.6（`m48 k2560 n16384`），剩下的一半压在 4×16 tile 的
   寄存器压力与 `vdupq` 发射开销上，8×8 tile 还有空间。
3. **但 ORT 用多线程已经反超。** 4 线程在大 M 形状跑到 62~92 GMAC/s，比单线程微内核快
   1.4~2.2×；微内核只在 M≤8 时领先（2~7×），而生产模型的 GEMM 恰好是 M=24/48。
   换言之，「手写内核替换 ORT 的 GEMM」这条路，在单线程口径下已经输，要赢必须同样多线程。

## 和“值不值得换 ORT”的关系

就算这颗内核在真机上跑到 40~60 GMAC/s，端到端也只能吃掉 GEMM 那一块
（25.6% 的 MAC），整体收益仍受 `PERF_BUDGET.md` 里的 Amdahl 天花板约束：
算子占比 s=26% 时最好也就 1.06~1.15×。真正的大头是**逐元素 34.7% + 数据搬运 23.2%**，
那部分要靠算子融合和 AOT，而不是手写 GEMM。

真机数据进一步收窄了这个判断：既然 ORT 4 线程在大 M 已到 62~92 GMAC/s，
手写后端的 GEMM 一侧没有增量空间；要继续推进只能是**整图重写**（自己吃掉 elementwise
与 kernel 启动开销），那是另一个量级的工程，且与 2,705 次 kernel 启动/chunk 的收益
高度重叠——先做算子融合验证收益更划算。

