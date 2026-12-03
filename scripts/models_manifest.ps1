# 生成 / 校验模型包清单（只记录 size + SHA256，权重本身不进 git）
#
#   pwsh scripts/models_manifest.ps1                 # 扫描 models/*，写入 docs/models_manifest.json
#   pwsh scripts/models_manifest.ps1 -Verify         # 按清单校验现有文件
#   pwsh scripts/models_manifest.ps1 -Markdown       # 打印可粘贴的 Markdown 表格
#   pwsh scripts/models_manifest.ps1 -Package xasr-3840ms-int8-combo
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
        "*3840*combo*" { return "生产：3840ms chunk + int8 + Swoosh 融合（需 swoosh feature）" }
        "*3840*" { return "基础包：3840ms chunk + int8 混合精度 + onnxsim（无自定义算子）" }
        "*1920*" { return "历史基线：1920ms chunk" }
        default  { return "未分类" }
    }
}

function Get-Packages([string]$root, [string]$only) {
    $dirs = @()
    $modelsRoot = Join-Path $root "models"
    if (Test-Path -LiteralPath $modelsRoot) {
        $dirs += Get-ChildItem -LiteralPath $modelsRoot -Directory
    }
    # 兼容旧布局：仓库根下的 models_xxx/子目录（用于校验历史清单）
    $dirs += Get-ChildItem -LiteralPath $root -Directory |
        Where-Object { $_.Name -like "models_*" } |
        ForEach-Object { Get-ChildItem -LiteralPath $_.FullName -Directory -ErrorAction SilentlyContinue }

    if ($only) {
        $dirs = $dirs | Where-Object { $_.Name -eq $only -or $_.Parent.Name -eq $only }
    }

    $result = @()
    $seen = @{}
    foreach ($d in $dirs | Sort-Object FullName) {
        $enc = Join-Path $d.FullName "encoder.onnx"
        if (-not (Test-Path -LiteralPath $enc)) { continue }
        $rel = $d.FullName.Substring($root.Length + 1).Replace("\", "/")
        if ($seen.ContainsKey($rel)) { continue }
        $seen[$rel] = $true

        $files = @()
        $total = 0
        foreach ($f in $filesOfInterest) {
            $p = Join-Path $d.FullName $f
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
            $parentName = $d.Parent.Name
            $pkgName = if ($parentName -eq "models") { $d.Name } else { $parentName }
            $subName = if ($parentName -eq "models") { "" } else { $d.Name }
            $result += [ordered]@{
                package     = $pkgName
                subdir      = $subName
                path        = $rel
                role        = Get-Role $d.Name
                total_bytes = $total
                files       = $files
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

$packages = @(Get-Packages $Root $Package)
if ($packages.Count -eq 0) {
    Write-Host "未找到模型包：models/* 下需要有含 encoder.onnx 的目录（先跑 scripts/fetch_model.ps1）" -ForegroundColor Yellow
    exit 1
}

$manifest = [ordered]@{
    generated_at = (Get-Date).ToString("yyyy-MM-ddTHH:mm:ssK")
    root         = "."
    packages     = $packages
}

$json = $manifest | ConvertTo-Json -Depth 6
Set-Content -LiteralPath $Out -Value $json -Encoding utf8
Write-Host "写入 $Out（$($packages.Count) 个包）" -ForegroundColor Green

if ($Markdown) {
    Write-Host ""
    Write-Host "| 包目录 | 文件 | 大小 (B) | SHA256 |"
    Write-Host "|---|---|---:|---|"
    foreach ($pkg in $packages) {
        foreach ($f in $pkg.files) {
            Write-Host ("| ``{0}`` | ``{1}`` | {2} | ``{3}`` |" -f $pkg.path, $f.name, $f.size, $f.sha256)
        }
    }
}
