# 生成 / 校验模型包清单（只记录 size + SHA256，不把权重进 git）
#
#   pwsh scripts/models_manifest.ps1
#   pwsh scripts/models_manifest.ps1 -Verify
#   pwsh scripts/models_manifest.ps1 -Markdown
#   pwsh scripts/models_manifest.ps1 -Package models_1920_int8_swoosh_combo
#
param(
    [string]$Root = (Split-Path -Parent $PSScriptRoot),
    [string]$Out = "",
    [string]$Package = "",
    [switch]$Verify,
    [switch]$Markdown
)

$ErrorActionPreference = "Stop"

if (-not $Out) { $Out = Join-Path $Root "docs\models_manifest.json" }

$filesOfInterest = @("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")

function Get-Role([string]$name) {
    switch -Wildcard ($name) {
        "models_1920_int8_swoosh_combo_ly" { return "combo + LayoutChain（等价候选，不强制上线）" }
        "models_1920_int8_swoosh_combo"    { return "生产候选（Swoosh 融合）" }
        "models_1920_int8"                 { return "base（混合精度 + onnxsim）" }
        "models_1920"                      { return "fp32 真值基准（桌面对齐/精度裁决）" }
        default                            { return "未分类" }
    }
}

function Get-Packages([string]$root, [string]$only) {
    $dirs = Get-ChildItem -LiteralPath $root -Directory |
        Where-Object { $_.Name -like "models_1920*" } |
        Sort-Object Name
    if ($only) { $dirs = $dirs | Where-Object { $_.Name -eq $only } }

    $result = @()
    foreach ($d in $dirs) {
        $subs = Get-ChildItem -LiteralPath $d.FullName -Directory |
            Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName "encoder.onnx") }
        foreach ($s in $subs) {
            $files = @()
            $total = 0
            foreach ($f in $filesOfInterest) {
                $p = Join-Path $s.FullName $f
                if (Test-Path -LiteralPath $p) {
                    $len = (Get-Item -LiteralPath $p).Length
                    $total += $len
                    $files += [ordered]@{
                        name   = $f
                        size   = $len
                        sha256 = (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower()
                    }
                }
            }
            if ($files.Count -gt 0) {
                $result += [ordered]@{
                    package     = $d.Name
                    subdir      = $s.Name
                    path        = ("$($d.Name)/$($s.Name)").Replace("\", "/")
                    role        = Get-Role $d.Name
                    total_bytes = $total
                    files       = $files
                }
            }
        }
    }
    return $result
}

if ($Verify) {
    if (-not (Test-Path -LiteralPath $Out)) {
        Write-Host "清单不存在：$Out；先运行不带 -Verify 生成。" -ForegroundColor Yellow
        exit 1
    }
    $manifest = Get-Content -LiteralPath $Out -Raw | ConvertFrom-Json
    $bad = 0
    $checked = 0
    foreach ($pkg in $manifest.packages) {
        foreach ($f in $pkg.files) {
            $p = Join-Path $Root ($pkg.path + "/" + $f.name)
            $checked++
            if (-not (Test-Path -LiteralPath $p)) {
                Write-Host "MISSING  $($pkg.path)/$($f.name)" -ForegroundColor Red
                $bad++
                continue
            }
            $len = (Get-Item -LiteralPath $p).Length
            if ($len -ne [int64]$f.size) {
                Write-Host "SIZE     $($pkg.path)/$($f.name)  期望 $($f.size)，实际 $len" -ForegroundColor Red
                $bad++
                continue
            }
            $sha = (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower()
            if ($sha -ne $f.sha256) {
                Write-Host "SHA256   $($pkg.path)/$($f.name)" -ForegroundColor Red
                Write-Host "         期望 $($f.sha256)" -ForegroundColor DarkGray
                Write-Host "         实际 $sha" -ForegroundColor DarkGray
                $bad++
            }
        }
    }
    if ($bad -eq 0) {
        Write-Host "PASS：$checked 个文件全部匹配 $Out" -ForegroundColor Green
        exit 0
    }
    Write-Host "FAIL：$bad / $checked 个文件不匹配" -ForegroundColor Red
    exit 1
}

$packages = Get-Packages $Root $Package
if ($packages.Count -eq 0) {
    Write-Host "未找到模型包（models_1920*/{sim,eval_dir}）" -ForegroundColor Yellow
    exit 1
}

$manifest = [ordered]@{
    generated_at = (Get-Date).ToString("yyyy-MM-ddTHH:mm:ss+08:00")
    root         = "."
    packages     = $packages
}

$json = $manifest | ConvertTo-Json -Depth 6
Set-Content -LiteralPath $Out -Value $json -Encoding utf8
Write-Host "写入 $Out（$($packages.Count) 个包）" -ForegroundColor Green

if ($Markdown) {
    Write-Host ""
    Write-Host "| 包 | 文件 | 大小 (B) | SHA256 |"
    Write-Host "|---|---|---:|---|"
    foreach ($pkg in $packages) {
        foreach ($f in $pkg.files) {
            Write-Host ("| ``{0}/{1}`` | ``{2}`` | {3} | ``{4}`` |" -f $pkg.package, $pkg.subdir, $f.name, $f.size, $f.sha256)
        }
    }
}
