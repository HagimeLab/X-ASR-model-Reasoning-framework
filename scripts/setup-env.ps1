# 环境自检：工具链 / ONNX Runtime / 模型包 / 构建产物 /（可选）NDK
#
#   pwsh scripts/setup-env.ps1               # 体检桌面链路，缺东西给提示
#   pwsh scripts/setup-env.ps1 -RequireBuild # 缺关键项时返回非零（可接 CI）
#   pwsh scripts/setup-env.ps1 -Android      # 额外检查 NDK
#
# 不依赖本机绝对路径，clone 到任何机器都能跑。
param(
    [string]$Root = (Split-Path -Parent $PSScriptRoot),
    [string]$Models = "models/xasr-3840ms-int8-combo",
    [string]$Ort = "",
    [switch]$Android,
    [switch]$RequireBuild
)

$ErrorActionPreference = "Continue"
$fail = 0
$warn = 0

function Ok([string]$name, [string]$detail = "") {
    Write-Host ("[ OK ] {0,-22} {1}" -f $name, $detail) -ForegroundColor Green
}
function Bad([string]$name, [string]$detail = "", [switch]$Soft) {
    if ($Soft) {
        Write-Host ("[WARN] {0,-22} {1}" -f $name, $detail) -ForegroundColor Yellow
        $script:warn++
    } else {
        Write-Host ("[FAIL] {0,-22} {1}" -f $name, $detail) -ForegroundColor Red
        $script:fail++
    }
}

function Resolve-UnderRoot([string]$p) {
    if ([System.IO.Path]::IsPathRooted($p)) { return $p }
    return (Join-Path $Root $p)
}

Write-Host "== 工具链 ==" -ForegroundColor Cyan
$rustc = Get-Command rustc -ErrorAction SilentlyContinue
$cargo = Get-Command cargo -ErrorAction SilentlyContinue
if ($rustc) { Ok "rustc" (& rustc --version) } else { Bad "rustc" "不在 PATH，装 rustup 后重开终端" }
if ($cargo) { Ok "cargo" ((& cargo --version 2>$null) | Select-Object -Last 1) } else { Bad "cargo" "不在 PATH" }

if ($rustc) {
    $hostTriple = (& rustc -vV 2>$null | Select-String '^host:' | ForEach-Object { $_.Line.Split(' ')[1] })
    if ($hostTriple) { Ok "host target" $hostTriple }
    $installed = (& rustup target list --installed 2>$null) -join " "
    if ($installed -match "aarch64-linux-android") { Ok "target" "aarch64-linux-android（可编 Android）" }
    else { Bad "target" "缺 aarch64-linux-android：rustup target add aarch64-linux-android" -Soft }
}

Write-Host ""
Write-Host "== ONNX Runtime（1.27+，运行时动态加载）==" -ForegroundColor Cyan
$names = if ($IsWindows) { @("onnxruntime.dll") }
         elseif ($IsMacOS) { @("libonnxruntime.dylib") }
         else { @("libonnxruntime.so", "libonnxruntime.so.1") }
$searchDirs = @()
if ($Ort) { $searchDirs += (Resolve-UnderRoot $Ort) }
if ($env:ORT_DYLIB_PATH) { $searchDirs += $env:ORT_DYLIB_PATH }
$searchDirs += @(
    (Join-Path $Root "target/release"),
    (Join-Path $Root $Models),
    (Get-Location).Path
)
$found = $null
foreach ($d in $searchDirs) {
    if (Test-Path -LiteralPath $d -PathType Leaf) { $found = $d; break }
    if (Test-Path -LiteralPath $d -PathType Container) {
        foreach ($n in $names) {
            $p = Join-Path $d $n
            if (Test-Path -LiteralPath $p) { $found = $p; break }
        }
    }
    if ($found) { break }
}
if ($found) {
    Ok "libonnxruntime" ("{0}  ({1:N0} B)" -f $found, (Get-Item -LiteralPath $found).Length)
} else {
    Bad "libonnxruntime" ("没找到 {0}：放到可执行文件同目录，或设 ORT_DYLIB_PATH，或用 --ort 指定" -f ($names -join " / "))
}

Write-Host ""
Write-Host "== 模型包 ==" -ForegroundColor Cyan
$modelDir = Resolve-UnderRoot $Models
$files = @("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")
if (Test-Path -LiteralPath $modelDir) {
    $missing = @()
    foreach ($f in $files) {
        $p = Join-Path $modelDir $f
        if (Test-Path -LiteralPath $p) {
            Ok $f ("{0:N0} B" -f (Get-Item -LiteralPath $p).Length)
        } else {
            Bad $f "缺失"
            $missing += $f
        }
    }
    if (-not $missing) { Ok "模型目录" $modelDir }
} else {
    Bad "模型目录" ("不存在：{0}；先跑 scripts/fetch_model.ps1" -f $modelDir)
}

Write-Host ""
Write-Host "== 构建产物 ==" -ForegroundColor Cyan
$exeName = if ($IsWindows) { "xasr-cli.exe" } else { "xasr-cli" }
$dirs = @((Join-Path $Root "target/release"))
try {
    $meta = (& cargo metadata --no-deps --format-version 1 2>$null) | ConvertFrom-Json
    if ($meta.target_directory) { $dirs = @(Join-Path $meta.target_directory "release") + $dirs }
} catch { }
$exe = $null
foreach ($d in $dirs) {
    $cand = Join-Path $d $exeName
    if (Test-Path -LiteralPath $cand) { $exe = $cand; break }
}
if (-not $exe) {
    $onPath = Get-Command $exeName -ErrorAction SilentlyContinue
    if ($onPath) { $exe = $onPath.Source }
}
if ($exe) { Ok "xasr-cli" $exe } else { Bad "xasr-cli" "未构建：cargo build --release" -Soft }

if ($Android) {
    Write-Host ""
    Write-Host "== Android NDK ==" -ForegroundColor Cyan
    $ndk = $env:ANDROID_NDK_HOME
    if (-not $ndk) { $ndk = $env:ANDROID_NDK_ROOT }
    $sdkNdk = Join-Path $env:LOCALAPPDATA "Android/Sdk/ndk"
    if (-not $ndk -and (Test-Path -LiteralPath $sdkNdk)) {
        $ndk = Get-ChildItem -LiteralPath $sdkNdk -Directory |
            Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
    }
    if ($ndk -and (Test-Path -LiteralPath $ndk)) { Ok "NDK" $ndk }
    else { Bad "NDK" "设 ANDROID_NDK_HOME（r26+），或构建时传 -Ndk" }
}

Write-Host ""
if ($fail -gt 0) {
    Write-Host ("自检未通过：{0} 项缺失，{1} 项提醒。" -f $fail, $warn) -ForegroundColor Red
    if ($RequireBuild) { exit 1 }
} else {
    Write-Host ("自检通过（{0} 项提醒）。" -f $warn) -ForegroundColor Green
}
exit 0
