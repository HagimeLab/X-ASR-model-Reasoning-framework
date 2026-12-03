#!/system/bin/sh
# Phase2 B 方案 A/B：base=xasr_sim（生产）vs hybrid2=xasr_hybrid2（4conv+25具体FFN簇融合）。
# 同一二进制 xasr-cli-fused（含全部 5 custom op；基线模型不引用域，无副作用）。
# 用法：sh bench_hybrid2.sh [ort_so] [rounds]
cd /data/local/tmp/xasr || exit 1
ORT=${1:-libonnxruntime.so}
R=${2:-4}
r=1
while [ "$r" -le "$R" ]; do
  echo "== base round$r =="
  ./xasr-cli-fused decode --models /data/local/tmp/xasr_sim --wav ext_easy_60s.wav --ort "$ORT" --threads 4 --tail-pad 2.1 --txt "k_h2base_$r.txt" --dump-tokens "k_h2base_$r.json" 2>&1 | grep -E 'timing|rtf|tokens|rss|error|Error'
  echo "== hybrid2 round$r =="
  ./xasr-cli-fused decode --models /data/local/tmp/xasr_hybrid2 --wav ext_easy_60s.wav --ort "$ORT" --threads 4 --tail-pad 2.1 --txt "k_h2hyb_$r.txt" --dump-tokens "k_h2hyb_$r.json" 2>&1 | grep -E 'timing|rtf|tokens|rss|error|Error'
  r=$((r+1))
done