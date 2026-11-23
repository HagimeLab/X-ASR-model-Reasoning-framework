#!/usr/bin/env bash
# 与 Python 参考实现逐位对齐。用法：bash tools/parity.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ORT="${ORT_DLL:-C:/Users/fan/AppData/Local/hermes/hermes-agent/venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll}"
MODELS="${XASR_MODELS:-D:/desktop/models/01_模型权重与部署包/基线_线上发布版_epoch99}"
BIN="${XASR_BIN:-C:/xasr-target/release/xasr-cli.exe}"

cd "$ROOT"
cargo build --release

fail=0
for c in ext_easy ext_kali train_domain; do
  echo "=== $c"
  mkdir -p "tests/out/${c}_rs"
  "$BIN" decode \
    --models "$MODELS" \
    --wav "tests/data/$c.wav" \
    --ort "$ORT" \
    --dump-fbank "tests/out/${c}_rs/fbank.bin" \
    --dump-enc "tests/out/${c}_rs/enc.bin" \
    --dump-tokens "tests/out/${c}_rs/tokens.json" \
    --quiet
  if ! python tools/compare.py "tests/out/${c}_py" "tests/out/${c}_rs"; then
    fail=1
  fi
done
exit "$fail"
