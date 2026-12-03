# 编译 Android 端 libxasr_jni.so（arm64-v8a）并拷到 jniLibs
# 用法： pwsh scripts/build_android.ps1 -Out app/src/main/jniLibs/arm64-v8a
param(
    [string]$Out = "dist/android/arm64-v8a",
    [string]$Ndk = "",
    [string]$TargetDir = "C:\xasr-target"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

if (-not $Ndk) { $Ndk = $env:ANDROID_NDK_HOME }
if (-not $Ndk) { $Ndk = $env:ANDROID_NDK_ROOT }
if (-not $Ndk) { $Ndk = "D:/android-ndk-r28c" }

$hostTag = if ($IsWindows -or $env:OS -eq "Windows_NT") { "windows-x86_64" }
           elseif ($IsMacOS) { "darwin-x86_64" }
           else { "linux-x86_64" }

# Windows 包里的 aarch64-linux-android30-clang 是无扩展名的 sh 脚本，cargo 直接 exec 会报 193，
# 因此这里统一用 clang.exe，目标三元组由仓库 .cargo/config.toml 的 rustflags 提供。
$clang = Join-Path $Ndk "toolchains/llvm/prebuilt/$hostTag/bin/clang.exe"
if (-not (Test-Path $clang)) {
    $clang = Join-Path $Ndk "toolchains/llvm/prebuilt/$hostTag/bin/clang"
}
if (-not (Test-Path $clang)) {
    throw "找不到 NDK clang：$clang（用 -Ndk 指定 NDK r26+ 路径）"
}

Write-Host "NDK   : $Ndk"
Write-Host "clang : $(Split-Path -Leaf $clang)"
Write-Host "target: aarch64-linux-android (arm64-v8a, API 30)"

$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = $clang
Push-Location $root
try {
    cargo build --release -p xasr-jni --target aarch64-linux-android --target-dir $TargetDir
    if ($LASTEXITCODE -ne 0) { throw "cargo build 失败（$LASTEXITCODE）" }
} finally {
    Pop-Location
}

$so = Join-Path $TargetDir "aarch64-linux-android/release/libxasr_jni.so"
if (-not (Test-Path $so)) { throw "产物不存在：$so" }

if (-not [System.IO.Path]::IsPathRooted($Out)) { $Out = Join-Path $root $Out }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
Copy-Item -LiteralPath $so -Destination $Out -Force

$item = Get-Item (Join-Path $Out "libxasr_jni.so")
Write-Host ("OK  {0}  {1:N0} B" -f $item.FullName, $item.Length)

if (-not (Test-Path (Join-Path $Out "libonnxruntime.so"))) {
    Write-Host "提示：同目录还缺 libonnxruntime.so（ORT 1.27.x arm64-v8a），运行时由 initOrt() 动态加载。"
}
