#!/usr/bin/env bash
# 编译 Android 端 libxasr_jni.so（arm64-v8a）并拷到指定目录
#
#   ./scripts/build_android.sh -o app/src/main/jniLibs/arm64-v8a
#   ./scripts/build_android.sh -o dist/android/arm64-v8a -n /path/to/android-ndk-r28c
#
# NDK 查找顺序：-n > ANDROID_NDK_HOME > ANDROID_NDK_ROOT > ~/Android/Sdk/ndk/<最新>
# 只支持 arm64-v8a。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="dist/android/arm64-v8a"
NDK="${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-}}"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"

while getopts "o:n:t:h" opt; do
  case "$opt" in
    o) OUT="$OPTARG" ;;
    n) NDK="$OPTARG" ;;
    t) TARGET_DIR="$OPTARG" ;;
    h) sed -n '2,7p' "$0"; exit 0 ;;
    *) exit 2 ;;
  esac
done

if [ -z "$NDK" ] && [ -d "$HOME/Android/Sdk/ndk" ]; then
  NDK="$(ls -1d "$HOME/Android/Sdk/ndk"/* 2>/dev/null | sort -V | tail -1 || true)"
fi
if [ -z "$NDK" ] || [ ! -d "$NDK" ]; then
  echo "找不到 NDK：用 -n 指定，或设置 ANDROID_NDK_HOME（需要 r26+）" >&2
  exit 1
fi

case "$(uname -s)" in
  Darwin) HOST_TAG="darwin-x86_64" ;;
  Linux)  HOST_TAG="linux-x86_64" ;;
  *)      echo "Windows 请用 build_android.ps1"; exit 1 ;;
esac

CLANG="$NDK/toolchains/llvm/prebuilt/$HOST_TAG/bin/aarch64-linux-android30-clang"
[ -x "$CLANG" ] || { echo "NDK 里找不到 clang：$CLANG（确认 r26+ 与宿主平台）" >&2; exit 1; }

echo "NDK   : $NDK"
echo "clang : $(basename "$CLANG")"
echo "target: aarch64-linux-android (arm64-v8a, API 30)"

export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CLANG"

case "$OUT" in
  /*) : ;;
  *) OUT="$ROOT/$OUT" ;;
esac

cd "$ROOT"
cargo build --release -p xasr-jni --target aarch64-linux-android --target-dir "$TARGET_DIR"

SO="$TARGET_DIR/aarch64-linux-android/release/libxasr_jni.so"
[ -f "$SO" ] || { echo "产物不存在：$SO" >&2; exit 1; }

mkdir -p "$OUT"
cp -f "$SO" "$OUT/"
ls -l "$OUT/libxasr_jni.so"

[ -f "$OUT/libonnxruntime.so" ] || \
  echo "提示：同目录还缺 libonnxruntime.so（ORT 1.27.x arm64-v8a），运行时由 initOrt() 动态加载。"
