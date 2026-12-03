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

输出的 `selftest asm-vdot: OK` 表示 asm 内核与标量参考**逐位一致**；
`GMAC/s` 就是这台机器上这颗内核的真实算力。

也可以在 x86 上用 qemu-user 做正确性验证（性能数字无意义）：

```bash
qemu-aarch64-static -cpu max ./xkernel
```

## 已知状态

- 主机（x86）：`selftest packed-scalar: OK`。
- qemu-user（`-cpu max`，ARMv8.2 dotprod 模拟）：`selftest asm-vdot: OK`，
  但算力只有 ~1.5 GMAC/s，这是模拟器开销，**不能当性能结论**。
- 真机数字待补：需要一台 dotprod 机型（A76/A77/A78/X1 及以后）跑上面那条 adb 命令。
- 还没做：`i8mm` 的 SMMLA 变体、per-row/per-col scale 的融合 epilogue、
  多线程按行切分、与 ORT `MatMulInteger` 的端到端对拍。

## 和“值不值得换 ORT”的关系

就算这颗内核在真机上跑到 40~60 GMAC/s，端到端也只能吃掉 GEMM 那一块
（25.6% 的 MAC），整体收益仍受 `PERF_BUDGET.md` 里的 Amdahl 天花板约束：
算子占比 s=26% 时最好也就 1.06~1.15×。真正的大头是**逐元素 34.7% + 数据搬运 23.2%**，
那部分要靠算子融合和 AOT，而不是手写 GEMM。

