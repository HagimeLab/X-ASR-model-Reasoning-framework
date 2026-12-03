#!/system/bin/sh
# 第 4 轮：track 端到端 jt1 vs jt2（8 对）+ decode 口径 jt2（8 对，补齐 jt1/jt2/jt4 曲线）。
cd /data/local/tmp/xasr || exit 1
r=1
while [ "$r" -le 8 ]; do
  if [ $((r % 2)) -eq 1 ]; then J1=1; J2=2; else J2=1; J1=2; fi
  OUT=$(./xasr-cli-pin track --models /data/local/tmp/xasr_combo_pkg --wav ext_easy_60s.wav \
    --ort libonnxruntime.so --threads 4 --join-threads $J1 --tail-pad 2.1 --txt /dev/null 2>&1)
  echo "track jt$J1 r$r $(echo "$OUT" | grep -E '^timing|^rtf' | tr '\n' ' ' | tr -s ' ')"
  OUT=$(./xasr-cli-pin track --models /data/local/tmp/xasr_combo_pkg --wav ext_easy_60s.wav \
    --ort libonnxruntime.so --threads 4 --join-threads $J2 --tail-pad 2.1 --txt /dev/null 2>&1)
  echo "track jt$J2 r$r $(echo "$OUT" | grep -E '^timing|^rtf' | tr '\n' ' ' | tr -s ' ')"
  r=$((r+1))
done
r=1
while [ "$r" -le 8 ]; do
  if [ $((r % 2)) -eq 1 ]; then J1=1; J2=2; else J2=1; J1=2; fi
  OUT=$(./xasr-cli-pin decode --models /data/local/tmp/xasr_combo_pkg --wav ext_easy_60s.wav \
    --ort libonnxruntime.so --threads 4 --join-threads $J1 --tail-pad 2.1 --txt /dev/null 2>&1)
  echo "decode jt$J1 r$r $(echo "$OUT" | grep '^timing' | tr -s ' ')"
  OUT=$(./xasr-cli-pin decode --models /data/local/tmp/xasr_combo_pkg --wav ext_easy_60s.wav \
    --ort libonnxruntime.so --threads 4 --join-threads $J2 --tail-pad 2.1 --txt /dev/null 2>&1)
  echo "decode jt$J2 r$r $(echo "$OUT" | grep '^timing' | tr -s ' ')"
  r=$((r+1))
done
