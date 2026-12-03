#!/system/bin/sh
# track-only 补充对照：第 9~16 对（设备降温后跑，与前 8 对合并统计）
cd /data/local/tmp/xasr || exit 1
MODELS=/data/local/tmp/xasr_combo_pkg
r=9
while [ "$r" -le 16 ]; do
  if [ $((r % 2)) -eq 1 ]; then T1=before; T2=pin; else T1=pin; T2=before; fi
  OUT=$(./xasr-cli-$T1 track --models $MODELS --wav ext_easy_60s.wav \
    --ort libonnxruntime.so --threads 4 --tail-pad 2.1 --txt "k_ba_tr_${T1}_${r}.json" 2>&1)
  echo "trk-$T1 r$r $(echo "$OUT" | grep -E '^timing|^rtf' | tr '\n' ' ' | tr -s ' ')"
  OUT=$(./xasr-cli-$T2 track --models $MODELS --wav ext_easy_60s.wav \
    --ort libonnxruntime.so --threads 4 --tail-pad 2.1 --txt "k_ba_tr_${T2}_${r}.json" 2>&1)
  echo "trk-$T2 r$r $(echo "$OUT" | grep -E '^timing|^rtf' | tr '\n' ' ' | tr -s ' ')"
  r=$((r+1))
done
md5sum k_ba_tr_*.json | sort -k2 | awk '{print $1}' | uniq -c
