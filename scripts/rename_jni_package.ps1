# 把 JNI 符号前缀与 Java 包名从 com.fan.shuatiku 换成你自己的
# 用法： pwsh scripts/rename_jni_package.ps1 -Package com.your.app
# 说明： JNI 符号名是 Java_<包名点换下划线>_<类名>_<方法名>，改完必须重新编译 .so。
param(
    [Parameter(Mandatory = $true)][string]$Package,
    [string]$JavaFile = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

if ($Package -notmatch '^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$') {
    throw "包名不合法：$Package（只允许小写字母/数字/下划线，用点分隔）"
}
if ($Package -match '_') {
    throw "包名含下划线时 JNI 需要转义（_ -> _1），本脚本不处理，请手动改。"
}

$OldSym = "Java_com_fan_shuatiku_XasrNative_"
$NewSym = "Java_" + ($Package -replace '\.', '_') + "_XasrNative_"

$libRs = Join-Path $root "crates/xasr-jni/src/lib.rs"
$text = Get-Content -LiteralPath $libRs -Raw
$n = ([regex]::Matches($text, [regex]::Escape($OldSym))).Count
$text = $text.Replace($OldSym, $NewSym)
Set-Content -LiteralPath $libRs -Value $text -NoNewline -Encoding utf8
Write-Host "lib.rs: $n 处符号 -> $NewSym"

$java = if ($JavaFile) { $JavaFile } else { Join-Path $root "android/XasrNative.java" }
if (Test-Path $java) {
    $jt = Get-Content -LiteralPath $java -Raw
    $jt = [regex]::Replace($jt, '(?m)^package\s+[\w.]+;', "package $Package;")
    Set-Content -LiteralPath $java -Value $jt -NoNewline -Encoding utf8
    Write-Host "java  : $(Split-Path -Leaf $java) package -> $Package"
}

Write-Host @"

下一步：
  1. 把 android/XasrNative.java 放到 src/main/java/$($Package -replace '\.', '/')/
  2. 重新编译：pwsh scripts/build_android.ps1 -Out <jniLibs>/arm64-v8a
  3. 全工程 grep 一遍 "com.fan.shuatiku" 确认没有遗漏
"@
