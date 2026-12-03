# L1 数值回归：同模型 / 同二进制 / 同线程，比较 fbank、encoder、tokens
#
#   pwsh scripts/parity.ps1 -Wav 60s.wav -Models models/xasr-3840ms-int8-combo -Threads 6 -Update
#   pwsh scripts/parity.ps1 -Wav 60s.wav -Models models/xasr-3840ms-int8-combo -Threads 6
#
# -Update 写基线；不带 -Update 则与基线比对（任何差异返回非零）。
# ONNX Runtime 与 xasr-cli 默认自动查找，也可用 -Ort / -Exe 指定。
# 注意：跨线程数只允许做 B 级等价（见 docs/ACCEPTANCE.md），本脚本默认要求逐位。
#
param(
    [Parameter(Mandatory = $true)][string]$Wav,
    [Parameter(Mandatory = $true)][string]$Models,
    [string]$Ort = "",
    [int]$Threads = 4,
    [double]$TailPad = 2.1,
    [string]$Exe = "",
    [string]$Tag = "",
    [string]$Root = (Split-Path -Parent $PSScriptRoot),
    [switch]$Update
)

$ErrorActionPreference = "Stop"

function Resolve-PathOrFail([string]$p, [string]$what) {
    $full = if ([System.IO.Path]::IsPathRooted($p)) { $p } else { Join-Path $Root $p }
    if (-not (Test-Path -LiteralPath $full)) {
        Write-Host "[FAIL] 找不到 $what：$full" -ForegroundColor Red
        exit 2
    }
    return (Resolve-Path -LiteralPath $full).Path
}

$wavPath = Resolve-PathOrFail $Wav "wav"
$modelDir = Resolve-PathOrFail $Models "模型目录"

# 可执行文件：-Exe > cargo 解析出的 target/release > PATH
if (-not $Exe) {
    $name = if ($IsWindows) { "xasr-cli.exe" } else { "xasr-cli" }
    $dirs = @((Join-Path $Root "target/release"))
    try {
        $meta = (& cargo metadata --no-deps --format-version 1 2>$null) | ConvertFrom-Json
        if ($meta.target_directory) { $dirs = @(Join-Path $meta.target_directory "release") + $dirs }
    } catch { }
    foreach ($d in $dirs) {
        $cand = Join-Path $d $name
        if (Test-Path -LiteralPath $cand) { $Exe = $cand; break }
    }
    if (-not $Exe) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd) { $Exe = $cmd.Source }
    }
}
if (-not $Exe -or -not (Test-Path -LiteralPath $Exe)) {
    Write-Host "[FAIL] 找不到 xasr-cli，先 cargo build --release，或用 -Exe 指定" -ForegroundColor Red
    exit 2
}
$Exe = (Resolve-Path -LiteralPath $Exe).Path

# ONNX Runtime：-Ort > 环境变量 > 交给 CLI 自动查找
$ortArgs = @()
if ($Ort) { $ortArgs = @("--ort", (Resolve-PathOrFail $Ort "onnxruntime")) }
elseif ($env:ORT_DYLIB_PATH) { $ortArgs = @("--ort", $env:ORT_DYLIB_PATH) }


$modelName = (Split-Path -Leaf $modelDir)
$pkgName = (Split-Path -Leaf (Split-Path -Parent $modelDir))
if (-not $Tag) { $Tag = "$pkgName`_$modelName`_t$Threads" }

$golden = Join-Path $Root "tests\golden\$Tag"
$work = Join-Path $env:TEMP ("xasr-parity-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $golden, $work | Out-Null

$fbank = Join-Path $work "f.bin"
$enc = Join-Path $work "e.bin"
$tok = Join-Path $work "t.json"
$txt = Join-Path $work "out.txt"

Write-Host "== 运行 ==" -ForegroundColor Cyan
Write-Host "$Exe decode --models $modelDir --wav $wavPath --threads $Threads --tail-pad $TailPad"
$sw = [System.Diagnostics.Stopwatch]::StartNew()
& $Exe decode --models $modelDir --wav $wavPath @ortArgs --threads $Threads `
    --tail-pad $TailPad --dump-fbank $fbank --dump-enc $enc --dump-tokens $tok `
    --txt $txt --quiet
$code = $LASTEXITCODE
$sw.Stop()
if ($code -ne 0) {
    Write-Host "[FAIL] xasr-cli 退出码 $code" -ForegroundColor Red
    exit 3
}

# 文本去空白后再哈希：排版差异不算回归
$outNorm = Join-Path $work "out.norm.bin"
[System.IO.File]::WriteAllText($outNorm, ((Get-Content -LiteralPath $txt -Raw) -replace "\s", ""))

function HashOf([string]$p) { (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower() }

$hashes = [ordered]@{
    fbank  = HashOf $fbank
    enc    = HashOf $enc
    tokens = HashOf $tok
    text   = HashOf $outNorm
}

$meta = [ordered]@{
    tag            = $Tag
    generated_at   = (Get-Date).ToString("yyyy-MM-ddTHH:mm:ss+08:00")
    wav            = (Split-Path -Leaf $wavPath)
    models         = $pkgName + "/" + $modelName
    encoder_sha256 = (Get-FileHash -LiteralPath (Join-Path $modelDir "encoder.onnx") -Algorithm SHA256).Hash.ToLower()
    binary_sha256  = (Get-FileHash -LiteralPath $Exe -Algorithm SHA256).Hash.ToLower()
    threads        = $Threads
    tail_pad       = $TailPad
    elapsed_ms     = [math]::Round($sw.Elapsed.TotalMilliseconds)
    hashes         = $hashes
}

$metaPath = Join-Path $golden "meta.json"
if ($Update) {
    $meta | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $metaPath -Encoding utf8
    Write-Host "已写基线：$metaPath" -ForegroundColor Green
    $hashes.GetEnumerator() | ForEach-Object { Write-Host ("  {0,-7} {1}" -f $_.Key, $_.Value) }
    exit 0
}

if (-not (Test-Path -LiteralPath $metaPath)) {
    Write-Host "基线不存在：$metaPath；先加 -Update" -ForegroundColor Yellow
    exit 4
}

$base = Get-Content -LiteralPath $metaPath -Raw | ConvertFrom-Json
$bad = 0
if ($base.encoder_sha256 -ne $meta.encoder_sha256) {
    Write-Host "[FAIL] encoder sha256 不一致（不是同一个模型包）" -ForegroundColor Red
    $bad++
}
if ($base.binary_sha256 -ne $meta.binary_sha256) {
    Write-Host "[WARN] 二进制不同（仅记录，不作失败；数值仍逐位比对）" -ForegroundColor Yellow
}
if ([int]$base.threads -ne $Threads) {
    Write-Host "[FAIL] 线程数不一致（$($base.threads) vs $Threads）" -ForegroundColor Red
    $bad++
}
foreach ($k in @("fbank", "enc", "tokens", "text")) {
    $old = $base.hashes.$k
    $new = $hashes[$k]
    if ($old -ne $new) {
        Write-Host ("[FAIL] {0,-7} 期望 {1}" -f $k, $old) -ForegroundColor Red
        Write-Host ("                实际 {0}" -f $new) -ForegroundColor DarkGray
        $bad++
    } else {
        Write-Host ("[ OK ] {0,-7} {1}" -f $k, $new) -ForegroundColor Green
    }
}

if ($bad -eq 0) {
    Write-Host "PASS：逐位一致（$($meta.elapsed_ms) ms）" -ForegroundColor Green
    exit 0
}
Write-Host "FAIL：$bad 项不一致" -ForegroundColor Red
exit 1
