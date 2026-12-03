#!/usr/bin/env bash
# 环境自检（macOS / Linux）：工具链 / ONNX Runtime / 模型包 / 构建产物
#
#   ./scripts/check-env.sh
#   MODELS=/data/models/xasr ./scripts/check-env.sh
#   ORT_LIB=/opt/onnxruntime/lib/libonnxruntime.so ./scripts/check-env.sh
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${MODELS:-$ROOT/models/xasr-3840ms-int8-combo}"
FAIL=0
WARN=0

ok()   { printf '[ OK ] %-22s %s\n' "$1" "$2"; }
bad()  { printf '[FAIL] %-22s %s\n' "$1" "$2"; FAIL=$((FAIL+1)); }
soft() { printf '[WARN] %-22s %s\n' "$1" "$2"; WARN=$((WARN+1)); }

echo "== 工具链 =="
if command -v rustc >/dev/null 2>&1; then ok rustc "$(rustc --version)"; else bad rustc "不在 PATH"; fi
if command -v cargo >/dev/null 2>&1; then ok cargo "$(cargo --version)"; else bad cargo "不在 PATH"; fi

echo ""
echo "== ONNX Runtime（1.27+）=="
LIBNAME="libonnxruntime.so"
if [ "$(uname -s)" = "Darwin" ]; then LIBNAME="libonnxruntime.dylib"; fi
FOUND=""
for d in "${ORT_LIB:-}" "$ROOT/target/release" "$MODELS" "$PWD" /usr/lib /usr/local/lib /opt/homebrew/lib /opt/onnxruntime/lib; do
  if [ -z "$d" ]; then continue; fi
  if [ -f "$d" ]; then FOUND="$d"; break; fi
  for n in "$LIBNAME" "$LIBNAME.1"; do
    if [ -f "$d/$n" ]; then FOUND="$d/$n"; break 2; fi
  done
done
if [ -n "$FOUND" ]; then ok libonnxruntime "$FOUND"; else
  soft libonnxruntime "没找到 $LIBNAME：放到可执行文件同目录，或设 ORT_DYLIB_PATH / --ort"
fi

echo ""
echo "== 模型包 =="
for f in encoder.onnx decoder.onnx joiner.onnx tokens.txt; do
  if [ -f "$MODELS/$f" ]; then ok "$f" "$(wc -c < "$MODELS/$f" | tr -d ' ') B"; else bad "$f" "缺失（先跑 scripts/fetch_model.sh）"; fi
done

echo ""
echo "== 构建产物 =="
if [ -x "$ROOT/target/release/xasr-cli" ]; then ok xasr-cli "$ROOT/target/release/xasr-cli"; else soft xasr-cli "未构建：cargo build --release"; fi
if command -v clang >/dev/null 2>&1 || [ -n "${ANDROID_NDK_HOME:-}" ]; then ok android "NDK 可见（可选）"; else soft android "未发现 NDK，只影响 Android 构建"; fi

echo ""
if [ "$FAIL" -gt 0 ]; then
  echo "自检未通过：$FAIL 项缺失，$WARN 项提醒。"
  exit 1
fi
echo "自检通过（$WARN 项提醒）。"
