#!/usr/bin/env bash
# 开发环境解耦：把「本机路径」集中到环境变量，别再改源码 / 改仓库配置
#
#   source scripts/dev-env.sh          # 直接写进当前 shell
#   bash scripts/dev-env.sh            # 只打印
#
# 覆盖的变量：
#   CARGO_TARGET_DIR
#   ORT_DYLIB_PATH
#   CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER / _RUSTFLAGS
#   XASR_JNI_PACKAGE / XASR_JNI_CLASS
set -u

_dev_env_sourced=0
[ "${BASH_SOURCE[0]}" != "$0" ] && _dev_env_sourced=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

find_ort() {
  if [ -n "${ORT_DYLIB_PATH:-}" ]; then echo "$ORT_DYLIB_PATH"; return; fi
  local names
  case "$(uname -s)" in
    Darwin) names="libonnxruntime.dylib" ;;
    *)      names="libonnxruntime.so libonnxruntime.so.1" ;;
  esac
  local d n
  for d in "${XASR_TARGET_DIR:-}" "$ROOT/target/release" "$ROOT/lib" "$ROOT/models"; do
    [ -n "$d" ] || continue
    for n in $names; do
      [ -f "$d/$n" ] && { echo "$d/$n"; return; }
    done
  done
  if command -v python3 >/dev/null 2>&1; then
    local dir
    dir="$(python3 - <<'PY' 2>/dev/null
import os, onnxruntime
print(os.path.join(os.path.dirname(onnxruntime.__file__), "capi"))
PY
)"
    for n in $names; do [ -f "$dir/$n" ] && { echo "$dir/$n"; return; }; done
  fi
}

find_ndk() {
  if [ -n "${ANDROID_NDK_HOME:-}" ]; then echo "$ANDROID_NDK_HOME"; return; fi
  if [ -n "${ANDROID_NDK_ROOT:-}" ]; then echo "$ANDROID_NDK_ROOT"; return; fi
  for base in "$HOME/Android/Sdk/ndk" "$HOME/Library/Android/sdk/ndk"; do
    [ -d "$base" ] && { ls -1d "$base"/* 2>/dev/null | sort -V | tail -1; return; }
  done
}

TARGET_DIR="${CARGO_TARGET_DIR:-${XASR_TARGET_DIR:-$ROOT/target}}"
ORT="$(find_ort || true)"
NDK="$(find_ndk || true)"

echo "# 仓库：$ROOT"
echo "export CARGO_TARGET_DIR=\"$TARGET_DIR\""
[ -n "$ORT" ] && echo "export ORT_DYLIB_PATH=\"$ORT\""
if [ -n "$NDK" ] && [ -d "$NDK" ]; then
  case "$(uname -s)" in
    Darwin) HOST_TAG=darwin-x86_64 ;;
    *)      HOST_TAG=linux-x86_64 ;;
  esac
  CLANG="$NDK/toolchains/llvm/prebuilt/$HOST_TAG/bin/aarch64-linux-android30-clang"
  [ -x "$CLANG" ] && echo "export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=\"$CLANG\""
fi
echo "export XASR_JNI_PACKAGE=\"${XASR_JNI_PACKAGE:-com.fan.shuatiku}\""
echo "export XASR_JNI_CLASS=\"${XASR_JNI_CLASS:-XasrNative}\""

if [ "$_dev_env_sourced" = "1" ]; then
  export CARGO_TARGET_DIR="$TARGET_DIR"
  [ -n "$ORT" ] && export ORT_DYLIB_PATH="$ORT"
  if [ -n "$NDK" ] && [ -d "$NDK" ] && [ -n "${CLANG:-}" ] && [ -x "$CLANG" ]; then
    export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CLANG"
    export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-Clink-arg=--target=aarch64-linux-android30"
  fi
  export XASR_JNI_PACKAGE="${XASR_JNI_PACKAGE:-com.fan.shuatiku}"
  export XASR_JNI_CLASS="${XASR_JNI_CLASS:-XasrNative}"
  echo "# 已写入当前 shell"
fi
