#!/system/bin/sh
# XNNPACK × fp16 组合验证：sh bench_xnn.sh <rounds>
# 11-17 轮 XNNPACK 输在 int8 动态量化模型（MatMulInteger/DQL 回落 CPU）；
# 这里喂全 fp16 模型，让 XNNPACK 的原生 fp16 GEMM 接管全部 MatMul/Conv。
cd /data/local/tmp/xasr || exit 1
R=$1
r=1
while [ "$r" -le "$R" ]; do
  echo "== x127fp16 r$r =="
  ./xasr-cli-d decode --models /data/local/tmp/xasr_fp16 --wav ext_easy_60s.wav --ort libonnxruntime.so --ep xnnpack --threads 4 --tail-pad 2.1 --txt "k_x127f_$r.txt" 2>&1 | grep -E 'timing|rtf|tokens|rss|Error' | head -4
  echo "== x132fp16 r$r =="
  ./xasr-cli-d decode --models /data/local/tmp/xasr_fp16 --wav ext_easy_60s.wav --ort ort132.so --ep xnnpack --threads 4 --tail-pad 2.1 --txt "k_x132f_$r.txt" 2>&1 | grep -E 'timing|rtf|tokens|rss|Error' | head -4
  echo "== x132base r$r =="
  ./xasr-cli-d decode --models /data/local/tmp/xasr_sim --wav ext_easy_60s.wav --ort ort132.so --ep xnnpack --threads 4 --tail-pad 2.1 --txt "k_x132b_$r.txt" 2>&1 | grep -E 'timing|rtf|tokens|rss|Error' | head -4
  r=$((r+1))
done