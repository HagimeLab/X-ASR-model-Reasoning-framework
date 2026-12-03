#!/system/bin/sh
# 第 3 轮：A) decode 口径 jt4 vs jt4+abatch（8 对，谁是谁看 tag）；
#         B) track 端到端 jt1 vs jt4（8 对，确认整体收益）。
cd /data/local/tmp/xasr || exit 1
r=1
while [ "$r" -le 8 ]; do
  if [ $((r % 2)) -eq 1 ]; then O1=""; O2="--abatch"; else O2=""; O1="--abatch"; fi
  OUT=$(./xasr-cli-pin decode --models /data/local/tmp/xasr_combo_pkg --wav ext_easy_60s.wav \
    --ort libonnxruntime.so --threads 4 --join-threads 4 $O1 \
    --tail-pad 2.1 --txt /dev/null --dump-tokens k_c_a_$r.json 2>&1)
  echo "a(jt4)      r$r $(echo "$OUT" | grep '^timing' | tr -s ' ')"
  OUT=$(./xasr-cli-pin decode --models /data/local/tmp/xasr_combo_pkg --wav ext_easy_60s.wav \
    --ort libonnxruntime.so --threads 4 --join-threads 4 $O2 \
    --tail-pad 2.1 --txt /dev/null --dump-tokens k_c_b_$r.json 2>&1)
  echo "b(jt4+ab)   r$r $(echo "$OUT" | grep '^timing' | tr -s ' ')"
  r=$((r+1))
done
r=1
while [ "$r" -le 8 ]; do
  if [ $((r % 2)) -eq 1 ]; then J1=1; J2=4; else J2=1; J1=4; fi
  OUT=$(./xasr-cli-pin track --models /data/local/tmp/xasr_combo_pkg --wav ext_easy_60s.wav \
    --ort libonnxruntime.so --threads 4 --join-threads $J1 --tail-pad 2.1 --txt /dev/null 2>&1)
  echo "track jt$J1 r$r $(echo "$OUT" | grep -E '^timing|^rtf' | tr '\n' ' ' | tr -s ' ')"
  OUT=$(./xasr-cli-pin track --models /data/local/tmp/xasr_combo_pkg --wav ext_easy_60s.wav \
    --ort libonnxruntime.so --threads 4 --join-threads $J2 --tail-pad 2.1 --txt /dev/null 2>&1)
  echo "track jt$J2 r$r $(echo "$OUT" | grep -E '^timing|^rtf' | tr '\n' ' ' | tr -s ' ')"
  r=$((r+1))
done
echo "== md5（a/b 两组应与基线逐位一致）=="
md5sum k_c_*.json | sort -k2 | head -8
md5sum k_c_*.json | sort | awk '{print $1}' | uniq -c
