#!/system/bin/sh
# 绑核 A/B：sdot 快核(cpu0-5, 28.9 GMAC/s) vs 慢核(cpu6-7, 14.2) vs 默认调度
cd /data/local/tmp/xasr || exit 1
R=$1
r=1
while [ "$r" -le "$R" ]; do
  echo "== default t4 r$r =="
  ./xasr-cli-prof decode --models /data/local/tmp/xasr_sim --wav ext_easy_60s.wav --ort libonnxruntime.so --threads 4 --tail-pad 2.1 --txt "k_pin_def_$r.txt" 2>&1 | grep -E 'timing|rtf|tokens|rss'
  echo "== fast6 t4 r$r =="
  taskset 3f ./xasr-cli-prof decode --models /data/local/tmp/xasr_sim --wav ext_easy_60s.wav --ort libonnxruntime.so --threads 4 --tail-pad 2.1 --txt "k_pin_f4_$r.txt" 2>&1 | grep -E 'timing|rtf|tokens|rss'
  echo "== fast6 t6 r$r =="
  taskset 3f ./xasr-cli-prof decode --models /data/local/tmp/xasr_sim --wav ext_easy_60s.wav --ort libonnxruntime.so --threads 6 --tail-pad 2.1 --txt "k_pin_f6_$r.txt" 2>&1 | grep -E 'timing|rtf|tokens|rss'
  echo "== slow2 t2 r$r =="
  taskset c0 ./xasr-cli-prof decode --models /data/local/tmp/xasr_sim --wav ext_easy_60s.wav --ort libonnxruntime.so --threads 2 --tail-pad 2.1 --txt "k_pin_s2_$r.txt" 2>&1 | grep -E 'timing|rtf|tokens|rss'
  r=$((r + 1))
done