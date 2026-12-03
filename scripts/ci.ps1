# 本地 CI：fmt / clippy / test / check（+ 可选 L1 parity）
#
#   pwsh scripts/ci.ps1
#   pwsh scripts/ci.ps1 -Strict                       # fmt 与 clippy 警告也阻断
#   pwsh scripts/ci.ps1 -Wav 60s.wav -Models models/xasr-3840ms-int8-combo -Threads 6
#
param(
    [string]$Wav = "",
    [string]$Models = "",
    [int]$Threads = 6,
    [string]$Root = (Split-Path -Parent $PSScriptRoot),
    [switch]$Strict,
    [switch]$SkipClippy
)

$ErrorActionPreference = "Continue"
Set-Location $Root
$fail = 0
$sw = [System.Diagnostics.Stopwatch]::StartNew()

function Step([string]$name) {
    Write-Host ""
    Write-Host ("== {0} ==" -f $name) -ForegroundColor Cyan
}

# 1) rustfmt
Step "cargo fmt --check"
$fmtOut = & cargo fmt --all --check 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "[ OK ] 格式一致" -ForegroundColor Green
} else {
    Write-Host "[WARN] 存在未格式化代码（运行 cargo fmt --all 修复）" -ForegroundColor Yellow
    $fmtOut | Select-Object -First 10 | ForEach-Object { Write-Host "       $_" }
    if ($Strict) { $fail++ }
}

# 2) clippy
if (-not $SkipClippy) {
    Step "cargo clippy"
    if ($Strict) {
        $clipOut = & cargo clippy --workspace --lib --bins --tests -- -D warnings 2>&1
        $clipCode = $LASTEXITCODE
    } else {
        $clipOut = & cargo clippy --workspace --lib --bins --tests --message-format short 2>&1
        $clipCode = $LASTEXITCODE
    }
    $warnCount = ($clipOut | Select-String -Pattern ": warning").Count
    $errCount = ($clipOut | Select-String -Pattern ": error").Count
    Write-Host ("clippy 退出码 {0}，error {1}，warning {2}" -f $clipCode, $errCount, $warnCount)
    if ($clipCode -ne 0) {
        $clipOut | Select-String -Pattern "error" | Select-Object -First 15 | ForEach-Object { Write-Host "       $_" -ForegroundColor Red }
        $fail++
    } elseif ($warnCount -gt 0) {
        $clipOut | Select-String -Pattern ": warning" | Select-Object -First 10 | ForEach-Object { Write-Host "       $_" -ForegroundColor Yellow }
        if ($Strict) { $fail++ }
    } else {
        Write-Host "[ OK ] 无警告" -ForegroundColor Green
    }
}

# 3) 单测
Step "cargo test --workspace"
$testOut = & cargo test --workspace 2>&1
$testCode = $LASTEXITCODE
$testOut | Select-String -Pattern "test result|running \d+ test|error\[" | ForEach-Object { Write-Host "       $_" }
if ($testCode -eq 0) { Write-Host "[ OK ] 测试通过" -ForegroundColor Green }
else { Write-Host "[FAIL] 测试失败" -ForegroundColor Red; $testOut | Select-Object -Last 20; $fail++ }

# 4) 生产目标编译（不含 device-only examples）
Step "cargo check（lib / bins / tests）"
$checkOut = & cargo check --workspace --lib --bins --tests 2>&1
$checkCode = $LASTEXITCODE
if ($checkCode -eq 0) { Write-Host "[ OK ] 编译通过" -ForegroundColor Green }
else { Write-Host "[FAIL] 编译失败" -ForegroundColor Red; $checkOut | Select-String "error" | Select-Object -First 15; $fail++ }

# 5) 可选 L1
if ($Wav) {
    Step "L1 parity"
    if (-not $Models) { $Models = "models/xasr-3840ms-int8-combo" }
    if (-not (Test-Path -LiteralPath (Join-Path $Root $Models))) {
        Write-Host "[FAIL] 模型目录不存在：$Models（先跑 scripts/fetch_model.ps1，或用 -Models 指定）" -ForegroundColor Red
        $fail++
    } else {
        & (Join-Path $PSScriptRoot "parity.ps1") -Wav $Wav -Models $Models -Threads $Threads
        if ($LASTEXITCODE -ne 0) { $fail++ }
    }
} else {
    Write-Host ""
    Write-Host "跳过 L1（未提供 -Wav）。完整口径见 docs/ACCEPTANCE.md。" -ForegroundColor DarkGray
}

$sw.Stop()
Write-Host ""
if ($fail -eq 0) {
    Write-Host ("CI PASS（{0:N1}s）" -f $sw.Elapsed.TotalSeconds) -ForegroundColor Green
    exit 0
}
Write-Host ("CI FAIL：{0} 项（{1:N1}s）" -f $fail, $sw.Elapsed.TotalSeconds) -ForegroundColor Red
exit 1
