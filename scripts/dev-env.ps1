# 开发环境解耦：把「本机路径」集中到环境变量，别再改源码 / 改仓库配置
#
#   pwsh scripts/dev-env.ps1            # 只打印建议值，不动当前会话
#   pwsh scripts/dev-env.ps1 -Apply     # 写进当前 PowerShell 会话
#
# 覆盖的变量：
#   CARGO_TARGET_DIR                          构建产物目录（仓库路径含中文/空格时建议指到纯 ASCII 目录）
#   CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER Windows GNU 工具链的 linker
#   CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER Android 交叉编译 linker
#   CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS  同上，API level 由这里给
#   ORT_DYLIB_PATH                            onnxruntime 动态库（或所在目录）
#   XASR_JNI_PACKAGE / XASR_JNI_CLASS          生成 JNI 符号用的包名/类名
#
# 这些变量 cargo / xasr-cli 都原生支持，所以 .cargo/config.toml 可以完全不写。
param(
    [switch]$Apply,
    [string]$TargetDir = "",
    [string]$OrtPath = "",
    [string]$Ndk = "",
    [string]$JniPackage = "com.fan.shuatiku",
    [string]$JniClass = "XasrNative"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$envs = [ordered]@{}

function First-Existing([string[]]$paths) {
    foreach ($p in $paths) { if ($p -and (Test-Path -LiteralPath $p)) { return (Resolve-Path -LiteralPath $p).Path } }
    return ""
}

function Find-Ort {
    if ($OrtPath) { return $OrtPath }
    if ($env:ORT_DYLIB_PATH) { return $env:ORT_DYLIB_PATH }
    $names = if ($IsWindows) { @("onnxruntime.dll") }
             elseif ($IsMacOS) { @("libonnxruntime.dylib") }
             else { @("libonnxruntime.so", "libonnxruntime.so.1") }
    $dirs = @()
    if ($env:XASR_TARGET_DIR) { $dirs += (Join-Path $env:XASR_TARGET_DIR "release") }
    $dirs += @((Join-Path $root "target/release"), (Join-Path $root "lib"), (Join-Path $root "models"))
    foreach ($d in $dirs) {
        foreach ($n in $names) {
            $p = Join-Path $d $n
            if (Test-Path -LiteralPath $p) { return (Resolve-Path -LiteralPath $p).Path }
        }
    }
    # Python 环境里的 ORT（pip install onnxruntime 后的 capi 目录）
    foreach ($py in @("python", "python3")) {
        $cmd = Get-Command $py -ErrorAction SilentlyContinue
        if (-not $cmd) { continue }
        try {
            $dir = & $py -c "import os,onnxruntime;print(os.path.join(os.path.dirname(onnxruntime.__file__),'capi'))" 2>$null
            if ($LASTEXITCODE -eq 0 -and $dir -and (Test-Path -LiteralPath $dir)) {
                foreach ($n in $names) {
                    $p = Join-Path $dir $n
                    if (Test-Path -LiteralPath $p) { return (Resolve-Path -LiteralPath $p).Path }
                }
            }
        } catch { }
    }
    return ""
}

function Find-Ndk {
    if ($Ndk) { return $Ndk }
    if ($env:ANDROID_NDK_HOME) { return $env:ANDROID_NDK_HOME }
    if ($env:ANDROID_NDK_ROOT) { return $env:ANDROID_NDK_ROOT }
    $sdkNdk = Join-Path $env:LOCALAPPDATA "Android/Sdk/ndk"
    if (Test-Path -LiteralPath $sdkNdk) {
        $newest = Get-ChildItem -LiteralPath $sdkNdk -Directory | Sort-Object Name -Descending | Select-Object -First 1
        if ($newest) { return $newest.FullName }
    }
    return ""
}

# --- 1. 构建产物目录 ---
if ($TargetDir) {
    $envs["CARGO_TARGET_DIR"] = $TargetDir
} elseif ($env:CARGO_TARGET_DIR) {
    $envs["CARGO_TARGET_DIR"] = $env:CARGO_TARGET_DIR
} elseif ($root -match '[^\x00-\x7F]') {
    # MinGW 的 ld 打不开非 ASCII 路径；默认给一个纯 ASCII 目录
    $envs["CARGO_TARGET_DIR"] = (Join-Path $env:USERPROFILE "xasr-target")
} else {
    $envs["CARGO_TARGET_DIR"] = (Join-Path $root "target")
}

# --- 2. 宿主 linker（只有 GNU 工具链才需要）---
if ($IsWindows) {
    $hostInfo = ""
    try { $hostInfo = (& rustc -vV 2>$null | Select-String '^host:').ToString() } catch { }
    if ($hostInfo -match "windows-gnu") {
        $gcc = First-Existing @(
            $env:MINGW_GCC,
            "C:/msys64/mingw64/bin/x86_64-w64-mingw32-gcc.exe",
            "C:/Strawberry/c/bin/x86_64-w64-mingw32-gcc.exe",
            "C:/mingw64/bin/x86_64-w64-mingw32-gcc.exe"
        )
        if (-not $gcc) {
            $cmd = Get-Command x86_64-w64-mingw32-gcc.exe -ErrorAction SilentlyContinue
            if ($cmd) { $gcc = $cmd.Source }
        }
        if ($gcc) { $envs["CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER"] = $gcc }
    }
}

# --- 3. Android 交叉编译 ---
$ndk = Find-Ndk
if ($ndk) {
    $hostTag = if ($IsWindows) { "windows-x86_64" } elseif ($IsMacOS) { "darwin-x86_64" } else { "linux-x86_64" }
    $clang = First-Existing @(
        (Join-Path $ndk "toolchains/llvm/prebuilt/$hostTag/bin/clang.exe"),
        (Join-Path $ndk "toolchains/llvm/prebuilt/$hostTag/bin/clang")
    )
    if ($clang) {
        $envs["CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER"] = $clang
        $envs["CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS"] = "-Clink-arg=--target=aarch64-linux-android30"
    }
}

# --- 4. ORT 与 JNI 包名 ---
$ort = Find-Ort
if ($ort) { $envs["ORT_DYLIB_PATH"] = $ort }
$envs["XASR_JNI_PACKAGE"] = $JniPackage
$envs["XASR_JNI_CLASS"] = $JniClass

# --- 输出 ---
Write-Host "仓库：$root" -ForegroundColor Cyan
Write-Host ""
foreach ($k in $envs.Keys) {
    $v = $envs[$k]
    Write-Host ("  {0,-45} = {1}" -f $k, $v)
}
Write-Host ""
if ($Apply) {
    foreach ($k in $envs.Keys) { Set-Item -Path "Env:$k" -Value $envs[$k] }
    Write-Host "已写入当前会话；新终端需重新执行。" -ForegroundColor Green
} else {
    Write-Host "只打印，未修改会话。要生效：pwsh scripts/dev-env.ps1 -Apply" -ForegroundColor DarkGray
}
if (-not $ort) {
    Write-Host "没找到 onnxruntime：用 -OrtPath 指定，或参考 README「ONNX Runtime 放哪」。" -ForegroundColor Yellow
}
