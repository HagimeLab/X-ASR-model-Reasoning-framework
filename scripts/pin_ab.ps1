# 大核亲和 A/B（真机）：同一二进制、同一条音频，交替跑 N 对，去 top2 尖峰取中位。
#
#   pwsh scripts/pin_ab.ps1 -Build                 # 交叉编译 CLI、推送、跑默认 5 个变体 × 8 对
#   pwsh scripts/pin_ab.ps1 -Threads 6 -Pairs 8    # 6 线程
#   pwsh scripts/pin_ab.ps1 -Cmd decode            # 用 decode 而非 track（默认 track = App 同路径）
#
# 变体（--threads 同一值，只有 cpuset / --pin 不同）：
#   A base    : 不限 cpuset，--pin off                      （现状）
#   B auto    : 不限 cpuset，--pin auto                     （Encoder 档：ORT worker + 调用线程钉大核）
#   C taskset : taskset <大核掩码> --pin off                （交叉验证：进程内钉核 ≈ taskset）
#   D app-off : taskset 0-7 --pin off                       （模拟 App 的 top-app cpuset）
#   E app-on  : taskset 0-7 --pin auto                      （Self 档：只钉调用线程 → fbank/joiner）
# 大核不足线程数时 B/C 自动跳过（规划会落到 Self 档，与 E 同义）；同构机全部跳过。
#
# 口径：每个变体每次都记录电池温度；输出中位数 / 去尖峰均值 / 相对 A、E 相对 D。

param(
    [string]$Serial = "",
    [string]$Cli = "/data/local/tmp/xasr/xasr-cli-pin",
    [string]$Dir = "/data/local/tmp/xasr",
    [string]$Wav = "ext_easy_60s.wav",
    [string]$Models = "/data/local/tmp/xasr_combo_pkg",
    [string]$Ort = "libonnxruntime.so",
    [int]$Threads = 4,
    [int]$Pairs = 8,
    [int]$SleepSec = 3,
    [string]$AppMask = "ff",   # 模拟 App 的 top-app cpuset（M600 Pro: cpu0-7）
    [ValidateSet("track", "decode")]
    [string]$Cmd = "track",
    [switch]$Build,
    [switch]$NoPush,
    [string]$Bin = ""   # 本地 Android CLI 路径；空则用 $env:XASR_ANDROID_CLI 或 cargo 解析出的 target dir
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot

if (-not $Bin) {
    if ($env:XASR_ANDROID_CLI) {
        $Bin = $env:XASR_ANDROID_CLI
    } else {
        $td = ""
        try {
            $meta = (& cargo metadata --no-deps --format-version 1 2>$null) | ConvertFrom-Json
            if ($meta) { $td = $meta.target_directory }
        } catch { }
        if (-not $td) {
            $td = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $repo "target" }
        }
        $Bin = Join-Path $td "aarch64-linux-android/release/xasr-cli"
    }
}

function AdbShell([string]$cmd) {
    $out = & adb -s $script:serial shell $cmd 2>&1
    return ($out -join "`n")
}

# ---- 0. 设备 ----
$devices = @(& adb devices 2>&1 | Select-Object -Skip 1 | Where-Object { $_ -match "`tdevice$" })
if ($Serial) { $script:serial = $Serial }
elseif ($devices.Count -eq 1) { $script:serial = ($devices[0] -split "`t")[0] }
elseif ($devices.Count -eq 0) { throw "没有 adb 设备（确认 USB 调试已授权）" }
else { throw "多台设备，请用 -Serial 指定：`n$($devices -join "`n")" }

Write-Host "== 设备 ==" -ForegroundColor Cyan
Write-Host ("model       {0}" -f (AdbShell "getprop ro.product.model").Trim())
Write-Host ("android     {0}" -f (AdbShell "getprop ro.build.version.release").Trim())
Write-Host ("online      {0}" -f (AdbShell "cat /sys/devices/system/cpu/online").Trim())
$capLines = AdbShell 'for c in /sys/devices/system/cpu/cpu[0-9]*; do echo -n "$(basename $c):"; cat $c/cpu_capacity 2>/dev/null || echo -; echo -n "/"; cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null || echo -; done' 
Write-Host ("capacity    {0}" -f ($capLines -replace "`n", "  "))
Write-Host ("shell cpuset {0}" -f ((AdbShell "grep Cpus_allowed_list /proc/self/status").Trim()))

# ---- 1. 构建与推送 ----
if ($Build) {
    Write-Host ""
    Write-Host "== 构建 Android CLI ==" -ForegroundColor Cyan
    Set-Location $repo
    & cargo build --release --target aarch64-linux-android -p xasr-cli --bins 2>&1 | Select-String -Pattern "error|Finished" | ForEach-Object { Write-Host "  $_" }
}
if (-not $NoPush) {
    if (Test-Path $Bin) {
        Write-Host "== 推送 $Bin -> ${Cli} ==" -ForegroundColor Cyan
        & adb -s $script:serial push $Bin $Cli | Out-Null
        AdbShell "chmod 755 $Cli" | Out-Null
    }
}
$name = Split-Path -Leaf $Cli
$rtfKey = if ($Cmd -eq "track") { "track" } else { "enc" }

# ---- 2. 拓扑探针（从 CLI 自己的 --pin off 诊断行拿 big 列表）----
$probe = AdbShell "cd $Dir && ./$name $Cmd --models $Models --wav $Wav --ort $Ort --threads $Threads --tail-pad 2.1 --pin off 2>&1"
$cpuLine = ($probe -split "`n" | Where-Object { $_ -match "^cpu\s" } | Select-Object -First 1)
if (-not $cpuLine) { throw "CLI 没有输出 cpu 拓扑行（二进制是否为带 --pin 的新版本？）：`n$probe" }
Write-Host ""
Write-Host "== CLI 探针 ==" -ForegroundColor Cyan
Write-Host $cpuLine.Trim()
$bigMatch = [regex]::Match($cpuLine, "big=\[([^\]]*)\]")
$big = @()
if ($bigMatch.Success -and $bigMatch.Groups[1].Value.Trim()) {
    $big = $bigMatch.Groups[1].Value.Split(",") | ForEach-Object { [int]$_.Trim() }
}
$allowedMatch = [regex]::Match($cpuLine, "allowed=\[([^\]]*)\]")
$allowed = @()
if ($allowedMatch.Success -and $allowedMatch.Groups[1].Value.Trim()) {
    $allowed = $allowedMatch.Groups[1].Value.Split(",") | ForEach-Object { [int]$_.Trim() }
}
function Mask([int[]]$cpus) { $m = 0; foreach ($c in $cpus) { $m = $m -bor (1 -shl $c) }; return ("{0:x}" -f $m) }
$bigMask = if ($big.Count) { Mask $big } else { "" }

# ---- 3. 变体定义 ----
$variants = [System.Collections.Generic.List[object]]::new()
$variants.Add(@{ Key = "A"; Name = "base   "; Taskset = ""; Pin = "off" })
if ($big.Count -ge $Threads) {
    $variants.Add(@{ Key = "B"; Name = "auto   "; Taskset = ""; Pin = "auto" })
    $variants.Add(@{ Key = "C"; Name = "taskset"; Taskset = $bigMask; Pin = "off" })
} elseif ($big.Count -gt 0) {
    Write-Host ("大核 {0} 个 < 线程 {1}：B/C 跳过（auto 会落到 Self 档，见 E）" -f $big.Count, $Threads) -ForegroundColor Yellow
} else {
    Write-Host "同构核或读不到容量：B/C/E 跳过" -ForegroundColor Yellow
}
$variants.Add(@{ Key = "D"; Name = "app-off"; Taskset = $AppMask; Pin = "off" })
if ($big.Count -gt 0) { $variants.Add(@{ Key = "E"; Name = "app-on "; Taskset = $AppMask; Pin = "auto" }) }

# ---- 4. 预热 + 线程亲和确认 ----
Write-Host ""
Write-Host "== 预热（丢弃）+ 线程亲和确认 ==" -ForegroundColor Cyan
$warm = AdbShell "cd $Dir && ./$name $Cmd --models $Models --wav $Wav --ort $Ort --threads $Threads --tail-pad 2.1 --pin auto 2>&1"
($warm -split "`n" | Where-Object { $_ -match "^(pin|thread)\s" }) | ForEach-Object { Write-Host ("  " + $_.Trim()) }

function RunOnce([string]$taskset, [string]$pin) {
    $ts = if ($taskset) { "taskset $taskset " } else { "" }
    $out = AdbShell "cd $Dir && ${ts}./$name $Cmd --models $Models --wav $Wav --ort $Ort --threads $Threads --tail-pad 2.1 --pin $pin 2>&1"
    $rtf = $null
    foreach ($line in ($out -split "`n")) {
        $m = [regex]::Match($line, "rtf\s+$rtfKey=([0-9.]+)")
        if ($m.Success) { $rtf = [double]$m.Groups[1].Value }
    }
    if ($null -eq $rtf) { throw "没解析到 rtf（$rtfKey）：`n$out" }
    $temp = (AdbShell "dumpsys battery | grep temperature") -replace "[^0-9]", ""
    $t = if ($temp) { [double]$temp / 10.0 } else { $null }
    Start-Sleep -Seconds $SleepSec
    return @{ Rtf = $rtf; Temp = $t }
}

# ---- 5. 交替跑 ----
$results = @{}
foreach ($v in $variants) { $results[$v.Key] = [System.Collections.Generic.List[object]]::new() }
Write-Host ""
Write-Host ("== {0} 对 × {1} 变体，threads={2}，cmd={3} ==" -f $Pairs, $variants.Count, $Threads, $Cmd) -ForegroundColor Cyan
for ($p = 1; $p -le $Pairs; $p++) {
    $order = $variants.ToArray()
    if ($p % 2 -eq 0) { [array]::Reverse($order) }
    foreach ($v in $order) {
        $r = RunOnce $v.Taskset $v.Pin
        $results[$v.Key].Add($r)
        $tempStr = if ($null -ne $r.Temp) { "{0:N1}C" -f $r.Temp } else { "-" }
        Write-Host ("  pair {0}  {1}  rtf {2:N3}  {3}" -f $p, $v.Name, $r.Rtf, $tempStr)
    }
}

# ---- 6. 汇总 ----
function Stats($list) {
    $vals = @($list | ForEach-Object { $_.Rtf } | Sort-Object)
    if ($vals.Count -gt 2) { $vals = $vals[0..($vals.Count - 3)] }   # 去 top2 尖峰
    $n = $vals.Count
    $med = if ($n % 2 -eq 1) { $vals[[int][math]::Floor($n / 2)] } else { ($vals[$n / 2 - 1] + $vals[$n / 2]) / 2 }
    $mean = ($vals | Measure-Object -Average).Average
    $temps = @($list | ForEach-Object { $_.Temp } | Where-Object { $null -ne $_ })
    $tavg = if ($temps.Count) { ($temps | Measure-Object -Average).Average } else { $null }
    return @{ Median = $med; Mean = $mean; N = $n; Temp = $tavg; Min = $vals[0]; Max = $vals[-1] }
}
Write-Host ""
Write-Host "== 汇总（去 top2 尖峰） ==" -ForegroundColor Cyan
$stats = @{}
foreach ($v in $variants) { $stats[$v.Key] = Stats $results[$v.Key] }
$base = $stats["A"].Median
$appOff = $stats["D"].Median
Write-Host ("{0}  {1,7} {2,7} {3,7} {4,7} {5,6}  {6}" -f "variant", "median", "mean", "min", "max", "temp", "vs A / vs D")
foreach ($v in $variants) {
    $s = $stats[$v.Key]
    $rel = "{0:N1}%" -f (($s.Median / $base - 1) * 100)
    if ($v.Key -eq "E") { $rel = "{0:N1}% / {1:N1}%" -f (($s.Median / $base - 1) * 100), (($s.Median / $appOff - 1) * 100) }
    $tempStr = if ($null -ne $s.Temp) { "{0:N1}C" -f $s.Temp } else { "-" }
    Write-Host ("{0}  {1,7:N3} {2,7:N3} {3,7:N3} {4,7:N3} {5,6}  {6}" -f $v.Name, $s.Median, $s.Mean, $s.Min, $s.Max, $tempStr, $rel)
}
Write-Host ""
Write-Host "判据：差异 <5% 不认墙钟（见 docs/ACCEPTANCE.md）；B≈C 说明进程内钉核生效；E vs D 是 App 场景的预期收益。" -ForegroundColor DarkGray
Write-Host ("设备：{0}，threads={1}，cmd={2}，pairs={3}，{4}" -f (AdbShell "getprop ro.product.model").Trim(), $Threads, $Cmd, $Pairs, (Get-Date -Format "yyyy-MM-dd HH:mm"))
