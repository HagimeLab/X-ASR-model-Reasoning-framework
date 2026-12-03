# 把示例 Java 桥 (android/XasrNative.java) 的包名/类名改成你自己的
#
#   pwsh scripts/rename_jni_package.ps1 -Package com.your.app
#   pwsh scripts/rename_jni_package.ps1 -Package com.your.app -Class NativeAsr
#   pwsh scripts/rename_jni_package.ps1 -Package com.your.app -NoWrite   # 只看提示
#
# 说明：Rust 源码不再包含任何包名，JNI 符号由 crates/xasr-jni/build.rs 在编译时
# 按 XASR_JNI_PACKAGE / XASR_JNI_CLASS 生成。本脚本只改示例 Java 文件，并告诉你
# 构建 .so 之前要设的两个环境变量。
param(
    [Parameter(Mandatory = $true)][string]$Package,
    [string]$Class = "XasrNative",
    [string]$JavaFile = "",
    [switch]$NoWrite
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

# Java 包名规范（ASCII，点分，每段首字符非数字）
if ($Package -notmatch '^[A-Za-z_$][A-Za-z0-9_$]*(\.[A-Za-z_$][A-Za-z0-9_$]*)+$') {
    throw "包名不合法：$Package（ASCII 标识符，用点分隔，至少两段）"
}
if ($Class -notmatch '^[A-Za-z_$][A-Za-z0-9_$]*$') {
    throw "类名不合法：$Class"
}

$java = if ($JavaFile) { $JavaFile } else { Join-Path $root "android/XasrNative.java" }

if (-not $NoWrite -and (Test-Path -LiteralPath $java)) {
    $jt = Get-Content -LiteralPath $java -Raw
    $jt = [regex]::Replace($jt, '(?m)^package\s+[\w.$]+;', "package $Package;")
    $jt = [regex]::Replace($jt, '(?m)^public final class\s+\w+', "public final class $Class")
    Set-Content -LiteralPath $java -Value $jt -NoNewline -Encoding utf8
    Write-Host "java: $(Split-Path -Leaf $java) -> $Package.$Class"
} elseif ($NoWrite) {
    Write-Host "java: 跳过写入（-NoWrite）"
}

$dir = $Package -replace '\.', '/'
Write-Host @"

构建 .so 前设置（Rust 源码不用改）：

  `$env:XASR_JNI_PACKAGE = "$Package"
  `$env:XASR_JNI_CLASS   = "$Class"
  pwsh scripts/build_android.ps1 -Out app/src/main/jniLibs/arm64-v8a

然后把 $(Split-Path -Leaf $java) 放到 src/main/java/$dir/，
包名/类名与上面两个变量保持一致。
"@
