#!/system/bin/sh
# A 方案全融合 A/B：base=xasr_sim vs afull=xasr_afull（conv SwooshR + FFN SwooshLFull 单 pass）。
# 用法：sh bench_afull.sh [ort_so] [rounds]
cd /data/local/tmp/xasr || exit 1
ORT=${1:-libonnxruntime.so}
R=${2:-4}
r=1
while [ "$r" -le "$R" ]; do
  echo "== base round$r =="
  ./xasr-cli-fused decode --models /data/local/tmp/xasr_sim --wav ext_easy_60s.wav --ort "$ORT" --threads 4 --tail-pad 2.1 --dump-tokens k_abase_$r.json 2>&1 | grep -E 'timing|rtf|tokens|rss|error|Error'
  echo "== afull round$r =="
  ./xasr-cli-fused decode --models /data/local/tmp/xasr_afull --wav ext_easy_60s.wav --ort "$ORT" --threads 4 --tail-pad 2.1 --dump-tokens k_aafull_$r.json 2>&1 | grep -E 'timing|rtf|tokens|rss|error|Error'
  r=$((r+1))
done