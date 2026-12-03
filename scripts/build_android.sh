#!/usr/bin/env bash
# 编译 Android 端 libxasr_jni.so（arm64-v8a）并拷到 jniLibs
# 用法： ./scripts/build_android.sh -o app/src/main/jniLibs/arm64-v8a
set -euo pipefail

OUT="dist/android/arm64-v8a"
NDK="${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-}}"
TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"

while getopts "o:n:t:h" opt; do
  case "$opt" in
    o) OUT="$OPTARG" ;;
    n) NDK="$OPTARG" ;;
    t) TARGET_DIR="$OPTARG" ;;
    h) sed -n '2,3p' "$0"; exit 0 ;;
    *) exit 2 ;;
  esac
done

if [ -z "$NDK" ]; then echo "请用 -n 或 ANDROID_NDK_HOME 指定 NDK（r26+）"; exit 1; fi

case "$(uname -s)" in
  Darwin) HOST_TAG="darwin-x86_64" ;;
  Linux)  HOST_TAG="linux-x86_64" ;;
  *)      echo "Windows 请用 build_android.ps1"; exit 1 ;;
esac

CLANG="$NDK/toolchains/llvm/prebuilt/$HOST_TAG/bin/aarch64-linux-android30-clang"
[ -x "$CLANG" ] || { echo "找不到 NDK clang：$CLANG"; exit 1; }

echo "NDK   : $NDK"
echo "target: aarch64-linux-android (arm64-v8a, API 30)"

export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CLANG"
cargo build --release -p xasr-jni --target aarch64-linux-android --target-dir "$TARGET_DIR"

SO="$TARGET_DIR/aarch64-linux-android/release/libxasr_jni.so"
[ -f "$SO" ] || { echo "产物不存在：$SO"; exit 1; }

mkdir -p "$OUT"
cp -f "$SO" "$OUT/"
ls -l "$OUT/libxasr_jni.so"

[ -f "$OUT/libonnxruntime.so" ] || \
  echo "提示：同目录还缺 libonnxruntime.so（ORT 1.27.x arm64-v8a），运行时由 initOrt() 动态加载。"
