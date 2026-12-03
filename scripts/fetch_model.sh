#!/usr/bin/env bash
# 下载生产模型包并解压到 models/（约 129 MB，走 GitHub Release 资产）
#
#   ./scripts/fetch_model.sh
#   ./scripts/fetch_model.sh --force
#   ./scripts/fetch_model.sh --out /data/models/xasr
#
# 校验不通过直接退出，不会写进 models/。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${ROOT}/models/xasr-3840ms-int8-combo"
URL="https://github.com/HagimeLab/X-ASR-model-Reasoning-framework/releases/download/model-xasr-zh-en-chunk3840ms-int8-combo/xasr-zh-en-zipformer2-chunk3840ms-int8-combo-onnxsim.zip"
SHA="32557e76cb6fb62783d3217c941749f9361de8f3c479be2cd5fb0609e4847a6e"
SIZE=128877185
FORCE=0

while [ $# -gt 0 ]; do
  case "$1" in
    --force) FORCE=1; shift ;;
    --out) OUT="$2"; shift 2 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "未知参数：$1"; exit 2 ;;
  esac
done

FILES="encoder.onnx decoder.onnx joiner.onnx tokens.txt"

have_all() {
  for f in $FILES; do [ -f "$OUT/$f" ] || return 1; done
}

if [ "$FORCE" -eq 0 ] && have_all; then
  echo "[ OK ] 模型已就位：$OUT"
  echo "       如需重新下载，加 --force"
  exit 0
fi

CACHE="${TMPDIR:-/tmp}/xasr-zh-en-chunk3840ms-int8-combo.zip"

if [ "$FORCE" -eq 1 ] || [ ! -f "$CACHE" ] || [ "$(wc -c < "$CACHE")" -ne "$SIZE" ]; then
  echo "下载 $URL"
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --retry 3 --retry-delay 2 -o "$CACHE" "$URL"
  else
    wget -O "$CACHE" "$URL"
  fi
fi

ACTUAL=$(wc -c < "$CACHE")
if [ "$ACTUAL" -ne "$SIZE" ]; then
  echo "大小不对：期望 $SIZE B，实际 $ACTUAL B" >&2
  exit 1
fi

echo "校验 SHA256 ..."
if command -v sha256sum >/dev/null 2>&1; then
  GOT=$(sha256sum "$CACHE" | awk '{print $1}')
else
  GOT=$(shasum -a 256 "$CACHE" | awk '{print $1}')
fi
if [ "$GOT" != "$SHA" ]; then
  echo "SHA256 不匹配：期望 $SHA，实际 $GOT" >&2
  exit 1
fi
echo "[ OK ] SHA256 匹配"

mkdir -p "$OUT"
unzip -o -q "$CACHE" -d "$OUT"

for f in $FILES; do
  [ -f "$OUT/$f" ] || { echo "解压后缺少 $f" >&2; exit 1; }
done

# 逐文件复核：Release 同时发布了 SHA256SUMS.txt（失败只告警，不影响使用）
SUMS_URL="${URL%/*}/SHA256SUMS.txt"
if curl -sL --fail --max-time 30 -o "$OUT/SHA256SUMS.txt" "$SUMS_URL" 2>/dev/null; then
  BAD=0
  while read -r HASH NAME _REST; do
    case " $FILES " in
      *" $NAME "*) ;;
      *) continue ;;
    esac
    if command -v sha256sum >/dev/null 2>&1; then
      GOT=$(sha256sum "$OUT/$NAME" | awk '{print $1}')
    else
      GOT=$(shasum -a 256 "$OUT/$NAME" | awk '{print $1}')
    fi
    if [ "$GOT" != "$HASH" ]; then
      echo "[WARN] $NAME 与 SHA256SUMS.txt 不一致" >&2
      BAD=$((BAD + 1))
    fi
  done < "$OUT/SHA256SUMS.txt"
  if [ "$BAD" -eq 0 ]; then echo "[ OK ] 逐文件校验与发布清单一致"; fi
else
  echo "[WARN] 未能取回 SHA256SUMS.txt（不影响使用）"
fi

ls -l "$OUT"
echo ""
echo "模型就绪：$OUT"
echo "下一步：cargo build --release，然后 xasr-cli decode --models \"$OUT\" --wav <16k.wav>"
