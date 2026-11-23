# 环境自检：工具链、链接器、NDK、ORT DLL、模型包、构建产物
#
#   pwsh scripts/setup-env.ps1
#   pwsh scripts/setup-env.ps1 -RequireBuild   # 缺关键项时返回非零
#
param(
    [string]$Root = (Split-Path -Parent $PSScriptRoot),
    [switch]$RequireBuild
)

$ErrorActionPreference = "Continue"
$fail = 0

function Check([string]$name, [string]$path, [switch]$Optional) {
    if (Test-Path -LiteralPath $path) {
        Write-Host ("[ OK ] {0,-24} {1}" -f $name, $path) -ForegroundColor Green
        return
    }
    $color = if ($Optional) { "Yellow" } else { "Red" }
    $tag = if ($Optional) { "[WARN]" } else { "[FAIL]" }
    Write-Host ("{0} {1,-24} {2}" -f $tag, $name, $path) -ForegroundColor $color
    if (-not $Optional) { $script:fail++ }
}

Write-Host "== 工具链 ==" -ForegroundColor Cyan
$rustc = Get-Command rustc -ErrorAction SilentlyContinue
$cargo = Get-Command cargo -ErrorAction SilentlyContinue
if ($rustc) { Write-Host ("[ OK ] rustc                   " + (& rustc --version)) -ForegroundColor Green }
else { Write-Host "[FAIL] rustc 不在 PATH" -ForegroundColor Red; $fail++ }
if ($cargo) { Write-Host ("[ OK ] cargo                   " + (& cargo --version)) -ForegroundColor Green }
else { Write-Host "[FAIL] cargo 不在 PATH" -ForegroundColor Red; $fail++ }

$targets = (& rustup target list --installed 2>$null) -join " "
foreach ($t in @("x86_64-pc-windows-gnu", "aarch64-linux-android")) {
    if ($targets -match [regex]::Escape($t)) {
        Write-Host ("[ OK ] target                  " + $t) -ForegroundColor Green
    } else {
        Write-Host ("[FAIL] target 缺失             " + $t + "  → rustup target add " + $t) -ForegroundColor Red
        $fail++
    }
}

Write-Host ""
Write-Host "== 链接器 / NDK ==" -ForegroundColor Cyan
Check "MinGW gcc" "C:\Strawberry\c\bin\x86_64-w64-mingw32-gcc.exe"
Check "NDK clang" "D:\android-ndk-r28c\toolchains\llvm\prebuilt\windows-x86_64\bin\clang.exe"

Write-Host ""
Write-Host "== 运行时 ==" -ForegroundColor Cyan
Check "ORT DLL (1.27)" "C:\Users\fan\AppData\Local\hermes\hermes-agent\venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll"
Check "构建产物 xasr-cli.exe" "C:\xasr-target\release\xasr-cli.exe" -Optional

Write-Host ""
Write-Host "== 模型包 ==" -ForegroundColor Cyan
$pkgs = @(
    "models_1920\eval_dir",
    "models_1920_int8\sim",
    "models_1920_int8_swoosh_combo\sim",
    "models_1920_int8_swoosh_combo_ly\sim"
)
foreach ($p in $pkgs) {
    $full = Join-Path $Root $p
    if (Test-Path -LiteralPath (Join-Path $full "encoder.onnx")) {
        $mb = [math]::Round((Get-Item -LiteralPath (Join-Path $full "encoder.onnx")).Length / 1MB, 1)
        Write-Host ("[ OK ] {0,-44} encoder {1} MB" -f $p, $mb) -ForegroundColor Green
    } else {
        Write-Host ("[WARN] {0,-44} 缺 encoder.onnx" -f $p) -ForegroundColor Yellow
    }
}
Check "模型清单" (Join-Path $Root "docs\models_manifest.json") -Optional

Write-Host ""
Write-Host "== 注意 ==" -ForegroundColor Cyan
Write-Host "  - MinGW ld 打不开中文路径：构建产物固定在 C:/xasr-target（仓库外）。"
Write-Host "  - ORT C++ shape-inference / 量化临时目录必须 ASCII，例如 D:\xasr-tmp。"
Write-Host "  - 交叉编译前确认 NDK 路径与 .cargo/config.toml 一致。"

if ($fail -gt 0) {
    Write-Host ""
    Write-Host "自检失败：$fail 项缺失。" -ForegroundColor Red
    if ($RequireBuild) { exit 1 }
} else {
    Write-Host ""
    Write-Host "自检通过。" -ForegroundColor Green
}
exit 0
