# 编译 Android 端 libxasr_jni.so（arm64-v8a）并拷到指定目录
#
#   pwsh scripts/build_android.ps1 -Out app/src/main/jniLibs/arm64-v8a
#   pwsh scripts/build_android.ps1 -Out dist/android/arm64-v8a -Ndk D:\android-ndk-r28c
#
# NDK 查找顺序：-Ndk > ANDROID_NDK_HOME > ANDROID_NDK_ROOT > Android SDK 的 ndk/ > 本机 android-ndk-*
# 只支持 arm64-v8a（框架用到 NEON 与 64 位地址，v7a 未验证）。
param(
    [string]$Out = "dist/android/arm64-v8a",
    [string]$Ndk = "",
    [string]$TargetDir = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

function Find-Ndk {
    param([string]$Explicit)
    if ($Explicit) { return $Explicit }
    if ($env:ANDROID_NDK_HOME) { return $env:ANDROID_NDK_HOME }
    if ($env:ANDROID_NDK_ROOT) { return $env:ANDROID_NDK_ROOT }

    $sdkNdk = Join-Path $env:LOCALAPPDATA "Android/Sdk/ndk"
    if (Test-Path -LiteralPath $sdkNdk) {
        $newest = Get-ChildItem -LiteralPath $sdkNdk -Directory |
            Sort-Object Name -Descending | Select-Object -First 1
        if ($newest) { return $newest.FullName }
    }
    # 独立解压的 NDK（仅当本机确实存在才采用）
    foreach ($base in @("D:/", "C:/")) {
        $hit = Get-ChildItem -LiteralPath $base -Directory -Filter "android-ndk-*" -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending | Select-Object -First 1
        if ($hit) { return $hit.FullName }
    }
    return ""
}

$Ndk = Find-Ndk $Ndk
if (-not $Ndk) {
    throw "找不到 Android NDK：用 -Ndk 指定，或设置 ANDROID_NDK_HOME（需要 r26+）"
}

$hostTag = if ($IsWindows -or $env:OS -eq "Windows_NT") { "windows-x86_64" }
           elseif ($IsMacOS) { "darwin-x86_64" }
           else { "linux-x86_64" }

# Windows 的 NDK 包里 aarch64-linux-android30-clang 是无扩展名的 sh 脚本，cargo 直接 exec 会报 193，
# 所以统一用 clang(.exe)，目标三元组通过 rustflags 传给链接器。
$clang = Join-Path $Ndk "toolchains/llvm/prebuilt/$hostTag/bin/clang.exe"
if (-not (Test-Path -LiteralPath $clang)) { $clang = Join-Path $Ndk "toolchains/llvm/prebuilt/$hostTag/bin/clang" }
if (-not (Test-Path -LiteralPath $clang)) { throw "NDK 里找不到 clang：$clang（确认 NDK r26+ 与宿主平台）" }

Write-Host "NDK   : $Ndk"
Write-Host "clang : $(Split-Path -Leaf $clang)"
Write-Host "target: aarch64-linux-android (arm64-v8a, API 30)"

$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = $clang
$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS = "-Clink-arg=--target=aarch64-linux-android30"

Push-Location $root
try {
    # 不写死 target-dir：优先 -TargetDir，否则读 cargo 解析出的实际目录（尊重 .cargo/config.toml）
    if (-not $TargetDir) {
        $meta = (& cargo metadata --no-deps --format-version 1 2>$null) | ConvertFrom-Json
        if (-not $meta) { throw "读取 cargo metadata 失败" }
        $TargetDir = $meta.target_directory
    }
    $buildArgs = @("build", "--release", "-p", "xasr-jni", "--target", "aarch64-linux-android")
    if ($TargetDir) { $buildArgs += @("--target-dir", $TargetDir) }
    & cargo @buildArgs
    if ($LASTEXITCODE -ne 0) { throw "cargo build 失败（$LASTEXITCODE）" }
} finally {
    Pop-Location
}

$so = Join-Path $TargetDir "aarch64-linux-android/release/libxasr_jni.so"
if (-not (Test-Path -LiteralPath $so)) { throw "产物不存在：$so" }

if (-not [System.IO.Path]::IsPathRooted($Out)) { $Out = Join-Path $root $Out }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
Copy-Item -LiteralPath $so -Destination $Out -Force

$item = Get-Item -LiteralPath (Join-Path $Out "libxasr_jni.so")
Write-Host ("OK  {0}  {1:N0} B" -f $item.FullName, $item.Length)

if (-not (Test-Path -LiteralPath (Join-Path $Out "libonnxruntime.so"))) {
    Write-Host "提示：同目录还缺 libonnxruntime.so（ORT 1.27.x arm64-v8a），运行时由 initOrt() 动态加载。"
}
