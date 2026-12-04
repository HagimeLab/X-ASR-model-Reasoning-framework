//! 手写 int8 GEMM 微内核验证（dotprod / SDOT）。
//!
//! 目的：在真机上量出「手写 kernel + 融合 epilogue」对 X-ASR 真实 GEMM 形状
//! （M=24/48、K=512..2560、N=512..2560）能跑到多少 GMAC/s，用来回答
//! “值不值得把 ORT 的 GEMM 换掉”。
//!
//! - aarch64：`no_std` 静态可执行，SDOT 用 inline asm（`vdotq_s32` 在 stable 上仍是
//!   unstable feature），不依赖 NDK / 不依赖 libc，adb push 即可跑。
//!   产物不到 30 KB，全部权重/缓冲都在 BSS，无任何动态依赖。
//! - 其它平台：跑标量参考实现，仅用于校验打包/索引逻辑。
//!
//! 构建（Windows，无 NDK，直接用 rustup 自带的 rust-lld）：
//! ```powershell
//! $env:RUSTFLAGS = "-C target-feature=+dotprod -C relocation-model=static -C strip=symbols " +
//!                  "-C linker=<rustup>/lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe " +
//!                  "-C link-arg=-nostdlib -C link-arg=-static -C link-arg=-no-pie"
//! cargo build --release --target aarch64-linux-android
//! adb push target/aarch64-linux-android/release/xkernel /data/local/tmp/
//! adb shell /data/local/tmp/xkernel
//! ```
//!
//! 注：`-C target-feature=+dotprod` 既让汇编器接受 `sdot`，也意味着在无 dotprod 的
//! 机器上会 SIGILL —— 本项目只面向 ARMv8.2+ 的机型。

#![cfg_attr(target_arch = "aarch64", no_std)]
#![cfg_attr(target_arch = "aarch64", no_main)]
#![allow(static_mut_refs)]

pub const M_MAX: usize = 64;
pub const K_MAX: usize = 2560;
pub const N_MAX: usize = 16384;
const KG_MAX: usize = K_MAX / 4; // 640
const NT_MAX: usize = N_MAX / 16; // 160

static mut A: [i8; M_MAX * K_MAX] = [0; M_MAX * K_MAX];
static mut BP: [u32; NT_MAX * KG_MAX * 16] = [0; NT_MAX * KG_MAX * 16];
static mut C: [i32; M_MAX * N_MAX] = [0; M_MAX * N_MAX];
static mut CREF: [i32; M_MAX * N_MAX] = [0; M_MAX * N_MAX];
static mut BBUF: [i8; K_MAX * N_MAX] = [0; K_MAX * N_MAX];

// ---------------------------------------------------------------- 标量参考

unsafe fn fill(seed: u64) {
    let mut s = seed;
    for i in 0..A.len() {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        A[i] = (s >> 33) as i8;
    }
}

/// 朴素 i8×i8→i32（行主序 B），只用于自检。
unsafe fn gemm_scalar(m: usize, k: usize, n: usize, a: &[i8], b: &[i8], c: &mut [i32]) {
    for i in 0..m {
        for j in 0..n {
            let mut acc: i32 = 0;
            for p in 0..k {
                acc += a[i * k + p] as i32 * b[p * n + j] as i32;
            }
            c[i * n + j] = acc;
        }
    }
}

/// 打包 B：`bp[(t*KG_MAX + g)*16 + lane]`，一个 u32 = 该列 k 组 4 个字节。
unsafe fn pack_b(k: usize, n: usize, b: &[i8], bp: &mut [u32]) {
    let kg = k.div_ceil(4);
    let nt = n.div_ceil(16);
    for t in 0..nt {
        for g in 0..kg {
            for lane in 0..16 {
                let col = t * 16 + lane;
                let mut v: u32 = 0;
                for q in 0..4 {
                    let row = g * 4 + q;
                    let byte = if row < k && col < n {
                        b[row * n + col] as u8
                    } else {
                        0
                    };
                    v |= (byte as u32) << (8 * q);
                }
                bp[(t * KG_MAX + g) * 16 + lane] = v;
            }
        }
    }
}

/// 用打包后的 B 跑标量（与微内核同一条数据通路，用来区分「打包错」和「asm 错」）。
unsafe fn gemm_packed_scalar(m: usize, k: usize, n: usize, a: &[i8], bp: &[u32], c: &mut [i32]) {
    let kg = k.div_ceil(4);
    for i in 0..m {
        for j in 0..n {
            let mut acc: i32 = 0;
            for g in 0..kg {
                let col = j;
                let w = bp[((col / 16) * KG_MAX + g) * 16 + (col % 16)];
                for q in 0..4 {
                    let p = g * 4 + q;
                    if p < k {
                        acc += a[i * k + p] as i32 * ((w >> (8 * q)) as u8 as i8) as i32;
                    }
                }
            }
            c[i * n + j] = acc;
        }
    }
}

// ---------------------------------------------------------------- aarch64 微内核

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;
    use core::arch::asm;

    /// 一条 SDOT：4 组 int8 点积累加到 4 个 int32 lane。
    #[inline(always)]
    pub unsafe fn vdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut o = acc;
        asm!(
            "sdot {0:v}.4s, {1:v}.16b, {2:v}.16b",
            inout(vreg) o, in(vreg) a, in(vreg) b,
            options(pure, nomem, nostack)
        );
        o
    }

    pub unsafe fn zero() -> int32x4_t {
        core::mem::zeroed()
    }

    /// 4(M) × 16(N) 微内核：每个 K4 组 16 条 SDOT。
    pub unsafe fn gemm_4x16(
        m: usize,
        k: usize,
        n: usize,
        a: &[i8],
        bp: &[u32],
        c: &mut [i32],
        t: usize,
    ) {
        let kg = k.div_ceil(4);

        for mi in 0..m.div_ceil(4) {
            let mut acc = [[zero(); 4]; 4]; // [row_in_tile][n_vec]
            for g in 0..kg {
                let p = ((t * 640) + g) * 16; // KG_MAX = 640
                let b0: int8x16_t =
                    core::mem::transmute(vld1q_s32(bp.as_ptr().add(p) as *const i32));
                let b1: int8x16_t =
                    core::mem::transmute(vld1q_s32(bp.as_ptr().add(p + 4) as *const i32));
                let b2: int8x16_t =
                    core::mem::transmute(vld1q_s32(bp.as_ptr().add(p + 8) as *const i32));
                let b3: int8x16_t =
                    core::mem::transmute(vld1q_s32(bp.as_ptr().add(p + 12) as *const i32));
                for r in 0..4 {
                    let row = mi * 4 + r;
                    if row >= m {
                        break;
                    }
                    let aw =
                        core::ptr::read_unaligned(a.as_ptr().add(row * k + g * 4) as *const u32);
                    let av: int8x16_t = core::mem::transmute(vdupq_n_s32(aw as i32));
                    acc[r][0] = vdot(acc[r][0], av, b0);
                    acc[r][1] = vdot(acc[r][1], av, b1);
                    acc[r][2] = vdot(acc[r][2], av, b2);
                    acc[r][3] = vdot(acc[r][3], av, b3);
                }
            }
            for r in 0..4 {
                let row = mi * 4 + r;
                if row >= m {
                    break;
                }
                for v in 0..4 {
                    let lanes: [i32; 4] = core::mem::transmute(acc[r][v]);
                    for lane in 0..4 {
                        let col = t * 16 + v * 4 + lane;
                        if col < n {
                            c[row * n + col] = lanes[lane];
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- 平台：输出 / 计时 / 启动

#[cfg(target_arch = "aarch64")]
mod plat {
    use core::arch::asm;

    pub unsafe fn sys3(n: u64, a: u64, b: u64, c: u64) -> i64 {
        let r: i64;
        asm!("svc #0", in("x8") n, inlateout("x0") a => r, in("x1") b, in("x2") c, options(nostack));
        r
    }

    pub unsafe fn sys4(n: u64, a: u64, b: u64, c: u64, d: u64) -> i64 {
        let r: i64;
        asm!("svc #0", in("x8") n, inlateout("x0") a => r, in("x1") b, in("x2") c, in("x3") d,
              options(nostack));
        r
    }

    pub fn out(s: &str) {
        unsafe {
            sys3(64, 1, s.as_ptr() as u64, s.len() as u64);
        }
    }

    /// clock_gettime(CLOCK_MONOTONIC) -> (ret, ns)
    pub unsafe fn clk_ns() -> (i64, u64) {
        let mut ts = [0u64; 2];
        let r = sys3(113, 1, ts.as_mut_ptr() as u64, 0);
        (r, ts[0].wrapping_mul(1_000_000_000).wrapping_add(ts[1]))
    }

    /// gettimeofday -> (ret, ns)，时钟源不可用时的兜底。
    pub unsafe fn gtod_ns() -> (i64, u64) {
        let mut tv = [0u64; 2];
        let r = sys3(169, tv.as_mut_ptr() as u64, 0, 0);
        (
            r,
            tv[0]
                .wrapping_mul(1_000_000_000)
                .wrapping_add(tv[1].wrapping_mul(1000)),
        )
    }

    pub fn now_ns() -> u64 {
        unsafe {
            let (r, v) = clk_ns();
            if r == 0 {
                return v;
            }
            gtod_ns().1
        }
    }

    pub fn cpuinfo_has(needle: &str) -> bool {
        unsafe {
            let fd = sys4(
                56,
                (-100i64) as u64,
                b"/proc/cpuinfo\0".as_ptr() as u64,
                0,
                0,
            );
            if fd < 0 {
                return false;
            }
            let mut buf = [0u8; 4096];
            let n = sys3(63, fd as u64, buf.as_mut_ptr() as u64, buf.len() as u64);
            sys3(57, fd as u64, 0, 0);
            if n <= 0 {
                return false;
            }
            let s = &buf[..n as usize];
            let hay = core::str::from_utf8_unchecked(s);
            hay.contains(needle)
        }
    }

    pub fn exit(code: i32) -> ! {
        unsafe {
            sys3(93, code as u64, 0, 0);
        }
        loop {}
    }
}

fn emit_num(mut v: u64, frac: u32) {
    let mut buf = [0u8; 32];
    let mut i = buf.len();
    if frac > 0 {
        let scale = 10u64.pow(frac);
        let mut f = v % scale;
        v /= scale;
        for _ in 0..frac {
            i -= 1;
            buf[i] = b'0' + (f % 10) as u8;
            f /= 10;
        }
        i -= 1;
        buf[i] = b'.';
    }
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    emit_bytes(&buf[i..]);
}

#[cfg(target_arch = "aarch64")]
fn emit_bytes(b: &[u8]) {
    plat::out(unsafe { core::str::from_utf8_unchecked(b) });
}

#[cfg(not(target_arch = "aarch64"))]
fn emit_bytes(b: &[u8]) {
    use std::io::Write;
    let _ = std::io::stdout().write_all(b);
}

fn emit(s: &str) {
    emit_bytes(s.as_bytes());
}

fn emit_f32(v: f32, frac: u32) {
    let scale = 10u64.pow(frac) as f32;
    emit_num((v * scale) as u64, frac);
}

// ---------------------------------------------------------------- 主流程

const SHAPES: [(usize, usize, usize); 7] = [
    (48, 512, 1152),
    (24, 768, 1536),
    (48, 512, 1920),
    (48, 1920, 512),
    (24, 2560, 768),
    (48, 1536, 512),
    (48, 512, 1024),
];

/// 大 N 扫描：固定 M=48、K=512，把 N 从 512 推到 16384，
/// 观察 GMAC/s 是否随 N 饱和（饱和 = 算力受限；掉头 = 带宽/缓存受限）。
const SHAPES_BIG_N: [(usize, usize, usize); 5] = [
    (48, 512, 512),
    (48, 512, 2048),
    (48, 512, 8192),
    (48, 512, 16384),
    (48, 2560, 16384),
];

/// M 扫描：固定 K=512、N=8192。算术强度 ≈ M（MAC / 读 B 的字节），
/// M 越小越逼近纯带宽场景，用来定位 roofline 的带宽一侧。
const SHAPES_M: [(usize, usize, usize); 6] = [
    (1, 512, 8192),
    (2, 512, 8192),
    (4, 512, 8192),
    (8, 512, 8192),
    (24, 512, 8192),
    (48, 512, 8192),
];

/// 纯顺序读带宽的测试缓冲（32 MiB，远超 A76 的 L3）。
static mut BWMEM: [u8; 32 << 20] = [0; 32 << 20];

/// 跑一次带预热的 GEMM 计时，返回 (best_ms, gmac, gmac_per_s)。
#[cfg(target_arch = "aarch64")]
unsafe fn bench_one(m: usize, k: usize, n: usize, iters: u32) -> (f64, f64, f64) {
    let a = &A[..m * k];
    pack_b(k, n, &BBUF[..k * n], &mut BP);
    for _ in 0..2 {
        for t in 0..n.div_ceil(16) {
            neon::gemm_4x16(m, k, n, a, &BP, &mut C[..m * n], t);
        }
    }
    let mut best = u64::MAX;
    for _ in 0..iters {
        let t0 = now_ns();
        for t in 0..n.div_ceil(16) {
            neon::gemm_4x16(m, k, n, a, &BP, &mut C[..m * n], t);
        }
        let dt = now_ns() - t0;
        if dt < best {
            best = dt;
        }
    }
    // 让 C 的结果活到计时之外，防止整段被优化掉。
    let mut ck: i64 = 0;
    for i in 0..m * n {
        ck = ck.wrapping_add(core::ptr::read_volatile(&C[i]) as i64);
    }
    if ck == i64::MIN {
        emit("!");
    }
    let gmac = (m * k * n) as f64 / 1e9;
    let ms = best as f64 / 1e6;
    (ms, gmac, gmac / (ms / 1000.0))
}

#[cfg(target_arch = "aarch64")]
unsafe fn emit_row(m: usize, k: usize, n: usize, iters: u32, r: (f64, f64, f64)) {
    let (ms, gmac, rate) = r;
    emit("   m");
    emit_num(m as u64, 0);
    emit(" k");
    emit_num(k as u64, 0);
    emit(" n");
    emit_num(n as u64, 0);
    emit("   ");
    emit_num(iters as u64, 0);
    emit("   ");
    emit_f32(ms as f32, 3);
    emit("   ");
    emit_f32(gmac as f32, 3);
    emit("   ");
    emit_f32(rate as f32, 1);
    emit("\n");
}

/// 单线程顺序读 32 MiB，测 DRAM 读带宽（GB/s = byte/ns）。
#[cfg(target_arch = "aarch64")]
unsafe fn bench_bw() {
    let len = BWMEM.len();
    let p = BWMEM.as_mut_ptr();
    for i in 0..len {
        core::ptr::write_volatile(p.add(i), (i as u8) | 1);
    }
    let mut best = u64::MAX;
    let mut ck: u64 = 0;
    for _ in 0..5 {
        let t0 = now_ns();
        let mut s: u64 = 0;
        let q = BWMEM.as_ptr() as *const u64;
        let nq = len / 8;
        let mut i = 0usize;
        while i < nq {
            s = s.wrapping_add(core::ptr::read_volatile(q.add(i)));
            i += 1;
        }
        let dt = now_ns() - t0;
        ck = ck.wrapping_add(s);
        if dt < best {
            best = dt;
        }
    }
    emit("mem read bw      ");
    emit_f32((len as f64 / best as f64) as f32, 1);
    emit(" GB/s  (32 MiB 顺序读, ck=");
    emit_num(ck & 0xffff, 0);
    emit(")\n");
}

unsafe fn run_all() {
    emit("\n== xkernel: int8 GEMM (dotprod) micro-benchmark ==\n");
    fill(0x5EED_C0DE_1234_5678);
    emit("cpuinfo dotprod(asimddp): ");
    #[cfg(target_arch = "aarch64")]
    {
        emit(if plat::cpuinfo_has("asimddp") {
            "yes"
        } else {
            "no"
        });
        emit("  i8mm: ");
        emit(if plat::cpuinfo_has("i8mm") {
            "yes"
        } else {
            "no"
        });
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        emit("n/a (host build)");
    }
    emit("\n");

    #[cfg(target_arch = "aarch64")]
    {
        let (rc, vc) = unsafe { plat::clk_ns() };
        let (rg, vg) = unsafe { plat::gtod_ns() };
        emit("diag clock_gettime ret=");
        emit_num(rc as u64, 0);
        emit(" val=");
        emit_num(vc, 0);
        emit(" | gettimeofday ret=");
        emit_num(rg as u64, 0);
        emit(" val=");
        emit_num(vg, 0);
        emit("\n");
    }

    // 自检：标量 vs 打包标量 vs asm
    let (m, k, n) = (24usize, 512usize, 1152usize);
    let a = &A[..m * k];
    let mut s = 0x1234_5678_9abc_def0u64;
    for i in 0..K_MAX * N_MAX {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        BBUF[i] = (s >> 35) as i8;
    }
    gemm_scalar(m, k, n, a, &BBUF[..k * n], &mut CREF[..m * n]);
    pack_b(k, n, &BBUF[..k * n], &mut BP);
    gemm_packed_scalar(m, k, n, a, &BP, &mut C[..m * n]);
    let mut bad = 0usize;
    for i in 0..m * n {
        if C[i] != CREF[i] {
            bad += 1;
        }
    }
    emit("selftest packed-scalar: ");
    emit(if bad == 0 { "OK" } else { "MISMATCH" });
    if bad > 0 {
        emit(" (");
        emit_num(bad as u64, 0);
        emit(")");
    }
    emit("\n");

    #[cfg(target_arch = "aarch64")]
    {
        // 本可执行文件是用 +dotprod 编出来的：真机若无 asimddp 会 SIGILL，
        // 因此仅告警不跳过（qemu-user 下 /proc/cpuinfo 是宿主的，检测不可信）。
        if !plat::cpuinfo_has("asimddp") {
            emit("warn: cpuinfo 未报告 asimddp，仍尝试执行 asm kernel\n");
        }
        for i in 0..m * n {
            C[i] = 0;
        }
        let nt = n.div_ceil(16);
        for t in 0..nt {
            neon::gemm_4x16(m, k, n, a, &BP, &mut C[..m * n], t);
        }
        let mut bad = 0usize;
        for i in 0..m * n {
            if C[i] != CREF[i] {
                bad += 1;
            }
        }
        emit("selftest asm-vdot:     ");
        emit(if bad == 0 { "OK" } else { "MISMATCH" });
        if bad > 0 {
            emit(" (");
            emit_num(bad as u64, 0);
            emit(")");
        }
        emit("\n");
    }

    #[cfg(target_arch = "aarch64")]
    {
        emit("\nshape            iters   best_ms   GMAC   GMAC/s\n");
        let mut sum_mac = 0f64;
        let mut sum_ms = 0f64;
        for &(m, k, n) in SHAPES.iter() {
            let a = &A[..m * k];
            pack_b(k, n, &BBUF[..k * n], &mut BP);
            let iters = 20u32;
            // 预热：把 A/C 拉进 cache，避免第一轮冷启动污染 best。
            for _ in 0..2 {
                for t in 0..n.div_ceil(16) {
                    neon::gemm_4x16(m, k, n, a, &BP, &mut C[..m * n], t);
                }
            }
            let mut best = u64::MAX;
            for _it in 0..iters {
                let t0 = now_ns();
                #[cfg(target_arch = "aarch64")]
                {
                    for t in 0..n.div_ceil(16) {
                        neon::gemm_4x16(m, k, n, a, &BP, &mut C[..m * n], t);
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    gemm_packed_scalar(m, k, n, a, &BP, &mut C[..m * n]);
                }
                let dt = now_ns() - t0;
                if dt < best {
                    best = dt;
                }
            }
            // 必须让 C 的结果“活”到计时之外：否则 LLVM 判定这批写全局无用会整段删掉，
            // 计时直接变 0（在 qemu 上实测踩过）。
            let mut ck: i64 = 0;
            for i in 0..m * n {
                ck = ck.wrapping_add(core::ptr::read_volatile(&C[i]) as i64);
            }
            let mac = (m * k * n) as f64;
            let gmac = mac / 1e9;
            let ms = best as f64 / 1e6;
            let rate = gmac / (ms / 1000.0);
            emit("m");
            emit_num(m as u64, 0);
            emit(" k");
            emit_num(k as u64, 0);
            emit(" n");
            emit_num(n as u64, 0);
            emit("   ");
            emit_num(iters as u64, 0);
            emit("   ");
            emit_f32(ms as f32, 3);
            emit("   ");
            emit_f32(gmac as f32, 3);
            emit("   ");
            emit_f32(rate as f32, 1);
            emit("   ck=");
            emit_num(ck.unsigned_abs(), 0);
            emit("\n");
            sum_mac += gmac;
            sum_ms += ms;
        }
        emit("total GMAC ");
        emit_f32(sum_mac as f32, 3);
        emit("  time ");
        emit_f32(sum_ms as f32, 3);
        emit(" ms  -> ");
        emit_f32((sum_mac / (sum_ms / 1000.0)) as f32, 1);
        emit(" GMAC/s\n");

        emit("\n-- 大 N 扫描 (M=48) --\n");
        for &(m, k, n) in SHAPES_BIG_N.iter() {
            let iters = if n >= 8192 { 5 } else { 10 };
            emit_row(m, k, n, iters, bench_one(m, k, n, iters));
        }

        emit("\n-- M 扫描 (K=512, N=8192) --\n");
        for &(m, k, n) in SHAPES_M.iter() {
            let iters = if m <= 2 { 20 } else { 10 };
            emit_row(m, k, n, iters, bench_one(m, k, n, iters));
        }

        emit("\n-- 内存带宽 --\n");
        bench_bw();

        emit("(参照：combo 包 6.61 GMAC/chunk，M600 Pro 端到端 410 ms/chunk)\n");
    }
}

#[cfg(target_arch = "aarch64")]
fn now_ns() -> u64 {
    plat::now_ns()
}

#[cfg(not(target_arch = "aarch64"))]
fn now_ns() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}

// libc 的 mem* 由编译器内建调用，no_std 静态链接时必须自带。
#[cfg(target_arch = "aarch64")]
#[no_mangle]
pub unsafe extern "C" fn memset(
    s: *mut core::ffi::c_void,
    c: i32,
    n: usize,
) -> *mut core::ffi::c_void {
    let d = s as *mut u8;
    let mut i = 0;
    while i < n {
        *d.add(i) = c as u8;
        i += 1;
    }
    s
}

#[cfg(target_arch = "aarch64")]
#[no_mangle]
pub unsafe extern "C" fn memcpy(
    d: *mut core::ffi::c_void,
    s: *const core::ffi::c_void,
    n: usize,
) -> *mut core::ffi::c_void {
    let (dd, ss) = (d as *mut u8, s as *const u8);
    let mut i = 0;
    while i < n {
        *dd.add(i) = *ss.add(i);
        i += 1;
    }
    d
}

#[cfg(target_arch = "aarch64")]
#[no_mangle]
pub unsafe extern "C" fn memmove(
    d: *mut core::ffi::c_void,
    s: *const core::ffi::c_void,
    n: usize,
) -> *mut core::ffi::c_void {
    let (dd, ss) = (d as *mut u8, s as *const u8);
    if (dd as usize) <= (ss as usize) {
        memcpy(d, s, n)
    } else {
        let mut i = n;
        while i > 0 {
            i -= 1;
            *dd.add(i) = *ss.add(i);
        }
        d
    }
}

#[cfg(target_arch = "aarch64")]
#[no_mangle]
pub unsafe extern "C" fn memcmp(
    a: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    n: usize,
) -> i32 {
    let (a, b) = (a as *const u8, b as *const u8);
    let mut i = 0;
    while i < n {
        let x = *a.add(i);
        let y = *b.add(i);
        if x != y {
            return x as i32 - y as i32;
        }
        i += 1;
    }
    0
}

#[cfg(target_arch = "aarch64")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    plat::out("panic\n");
    plat::exit(101)
}

#[cfg(target_arch = "aarch64")]
#[no_mangle]
pub extern "C" fn _start() -> ! {
    unsafe { run_all() };
    plat::exit(0)
}

#[cfg(not(target_arch = "aarch64"))]
fn main() {
    unsafe { run_all() };
}

