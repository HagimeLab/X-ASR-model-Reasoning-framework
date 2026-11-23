#!/system/bin/sh
# 真机交替 A/B 测速：sh bench_ab.sh <tagA> <dirA> <tagB> <dirB> <ort.so> <rounds>
# 同一 60s 音频、4 线程、补尾 2.1s，与生产口径一致；交替跑抵消后台负载漂移。
cd /data/local/tmp/xasr || exit 1
A=$1; DA=$2; B=$3; DB=$4; ORT=$5; R=$6
r=1
while [ "$r" -le "$R" ]; do
  echo "== $A round$r =="
  ./xasr-cli-d decode --models "$DA" --wav ext_easy_60s.wav --ort "$ORT" --threads 4 --tail-pad 2.1 --txt "k_${A}_$r.txt" --dump-tokens "k_${A}_$r.json" 2>&1 | grep -E 'timing|rtf|tokens|rss'
  echo "== $B round$r =="
  ./xasr-cli-d decode --models "$DB" --wav ext_easy_60s.wav --ort "$ORT" --threads 4 --tail-pad 2.1 --txt "k_${B}_$r.txt" --dump-tokens "k_${B}_$r.json" 2>&1 | grep -E 'timing|rtf|tokens|rss'
  r=$((r+1))
done