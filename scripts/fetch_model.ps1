# 下载生产模型包并解压到 models/（约 129 MB，走 GitHub Release 资产）
#
#   pwsh scripts/fetch_model.ps1                 # 下载 + 校验 + 解压
#   pwsh scripts/fetch_model.ps1 -Force          # 已有也重新下
#   pwsh scripts/fetch_model.ps1 -OutDir D:\models\xasr
#
# 校验不通过会直接报错并保留 zip 供排查，不会写进 models/。
param(
    [string]$Root = (Split-Path -Parent $PSScriptRoot),
    [string]$OutDir = "models/xasr-3840ms-int8-combo",
    [string]$Url = "https://github.com/HagimeLab/X-ASR-model-Reasoning-framework/releases/download/model-xasr-zh-en-chunk3840ms-int8-combo/xasr-zh-en-zipformer2-chunk3840ms-int8-combo-onnxsim.zip",
    [string]$Sha256 = "c0da9e444de7eda7c4b83a0cc6a481b99660b029b282812988f804145fa2a1fd",
    [long]$Size = 128876791,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

function Resolve-UnderRoot([string]$p) {
    if ([System.IO.Path]::IsPathRooted($p)) { return $p }
    return (Join-Path $Root $p)
}

$out = Resolve-UnderRoot $OutDir
$files = @("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")

if (-not $Force -and (Test-Path -LiteralPath $out)) {
    $missing = $files | Where-Object { -not (Test-Path -LiteralPath (Join-Path $out $_)) }
    if (-not $missing) {
        Write-Host "[ OK ] 模型已就位：$out" -ForegroundColor Green
        Write-Host "       如需重新下载，加 -Force"
        exit 0
    }
    Write-Host ("[WARN] 目录存在但缺少：{0}，继续下载" -f ($missing -join ", ")) -ForegroundColor Yellow
}

$cache = Join-Path $env:TEMP "xasr-zh-en-chunk3840ms-int8-combo.zip"

if (-not (Test-Path -LiteralPath $cache) -or $Force -or (Get-Item -LiteralPath $cache).Length -ne $Size) {
    if (Test-Path -LiteralPath $cache) { Remove-Item -LiteralPath $cache -Force }
    Write-Host "下载 $Url"
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        & $curl.Source -L --fail --retry 3 --retry-delay 2 -o $cache $Url
        if ($LASTEXITCODE -ne 0) { throw "下载失败（curl 退出码 $LASTEXITCODE）" }
    } else {
        # 老系统没有 curl.exe，退回 .NET 下载（无断点续传）
        Invoke-WebRequest -Uri $Url -OutFile $cache -UseBasicParsing
    }
}

$len = (Get-Item -LiteralPath $cache).Length
if ($len -ne $Size) {
    throw "大小不对：期望 $Size B，实际 $len B。删掉 $cache 重试，或检查网络/代理。"
}

Write-Host "校验 SHA256 ..."
$sha = (Get-FileHash -LiteralPath $cache -Algorithm SHA256).Hash.ToLower()
if ($sha -ne $Sha256.ToLower()) {
    throw "SHA256 不匹配：期望 $Sha256，实际 $sha。zip 可能下载不完整，已保留在 $cache。"
}
Write-Host "[ OK ] SHA256 匹配" -ForegroundColor Green

New-Item -ItemType Directory -Force -Path $out | Out-Null
Expand-Archive -LiteralPath $cache -DestinationPath $out -Force

$missing = $files | Where-Object { -not (Test-Path -LiteralPath (Join-Path $out $_)) }
if ($missing) { throw ("解压后缺少：{0}（zip 结构不符合预期）" -f ($missing -join ", ")) }

# 逐文件复核：Release 同时发布了 SHA256SUMS.txt，取回来对着核一遍（失败只告警，不影响使用）
$sumsUrl = $Url.Substring(0, $Url.LastIndexOf('/') + 1) + "SHA256SUMS.txt"
$sumsPath = Join-Path $out "SHA256SUMS.txt"
try {
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        & $curl.Source -sL --fail --max-time 30 -o $sumsPath $sumsUrl
    } else {
        Invoke-WebRequest -Uri $sumsUrl -OutFile $sumsPath -UseBasicParsing
    }
    if (Test-Path -LiteralPath $sumsPath) {
        $bad = @()
        foreach ($line in Get-Content -LiteralPath $sumsPath) {
            $parts = $line -split '\s+'
            if ($parts.Count -lt 2 -or $parts[1] -notin $files) { continue }
            $fp = Join-Path $out $parts[1]
            $actual = (Get-FileHash -LiteralPath $fp -Algorithm SHA256).Hash.ToLower()
            if ($actual -ne $parts[0].ToLower()) { $bad += $parts[1] }
        }
        if ($bad.Count -gt 0) {
            Write-Host ("[WARN] 与 SHA256SUMS.txt 不一致：{0}" -f ($bad -join ", ")) -ForegroundColor Yellow
        } else {
            Write-Host "[ OK ] 逐文件校验与发布清单一致" -ForegroundColor Green
        }
    }
} catch {
    Write-Host "[WARN] 未能取回 SHA256SUMS.txt（不影响使用）" -ForegroundColor Yellow
}

Write-Host ""
Get-ChildItem -LiteralPath $out -File | ForEach-Object {
    Write-Host ("  {0,-14} {1,12:N0} B" -f $_.Name, $_.Length)
}
Write-Host ""
Write-Host "模型就绪：$out" -ForegroundColor Green
Write-Host "下一步：cargo build --release，然后 xasr-cli decode --models `"$out`" --wav <16k.wav>"

