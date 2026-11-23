#!/system/bin/sh
# ORT 版本 × 模型 三方交替 A/B：sh bench_ort.sh <rounds>
cd /data/local/tmp/xasr || exit 1
R=$1
r=1
while [ "$r" -le "$R" ]; do
  echo "== o127base r$r =="
  ./xasr-cli-d decode --models /data/local/tmp/xasr_sim --wav ext_easy_60s.wav --ort libonnxruntime.so --threads 4 --tail-pad 2.1 --txt "k_o127b_$r.txt" --dump-tokens "k_o127b_$r.json" 2>&1 | grep -E 'timing|rtf|tokens|rss'
  echo "== o132base r$r =="
  ./xasr-cli-d decode --models /data/local/tmp/xasr_sim --wav ext_easy_60s.wav --ort ort132.so --threads 4 --tail-pad 2.1 --txt "k_o132b_$r.txt" --dump-tokens "k_o132b_$r.json" 2>&1 | grep -E 'timing|rtf|tokens|rss'
  echo "== o132qdq r$r =="
  ./xasr-cli-d decode --models /data/local/tmp/xasr_qdq --wav ext_easy_60s.wav --ort ort132.so --threads 4 --tail-pad 2.1 --txt "k_o132q_$r.txt" --dump-tokens "k_o132q_$r.json" 2>&1 | grep -E 'timing|rtf|tokens|rss'
  r=$((r+1))
done