#!/system/bin/sh
# 第 6 轮：env-pool（自旋开）。
# A) track 端到端：jt1（现状）vs env-pool，8 对
# B) decode：jt4（各自建池）vs env-pool，8 对（token md5 逐位校验）
cd /data/local/tmp/xasr || exit 1
r=1
while [ "$r" -le 8 ]; do
  if [ $((r % 2)) -eq 1 ]; then A=base; B=pool; else A=pool; B=base; fi
  for V in $A $B; do
    if [ "$V" = "base" ]; then F="--join-threads 1"; else F="--env-pool"; fi
    OUT=$(./xasr-cli-pin track --models /data/local/tmp/xasr_combo_pkg --wav ext_easy_60s.wav \
      --ort libonnxruntime.so --threads 4 $F --tail-pad 2.1 --txt /dev/null 2>&1)
    echo "track-$V r$r $(echo "$OUT" | grep -E '^timing|^rtf' | tr '\n' ' ' | tr -s ' ')"
    echo "$OUT" | grep -iE 'error|panic|未知' | head -2
  done
  r=$((r+1))
done
r=1
while [ "$r" -le 8 ]; do
  if [ $((r % 2)) -eq 1 ]; then A=jt4; B=pool; else A=pool; B=jt4; fi
  for V in $A $B; do
    if [ "$V" = "jt4" ]; then F="--join-threads 4"; else F="--env-pool"; fi
    OUT=$(./xasr-cli-pin decode --models /data/local/tmp/xasr_combo_pkg --wav ext_easy_60s.wav \
      --ort libonnxruntime.so --threads 4 $F --tail-pad 2.1 --txt /dev/null --dump-tokens "k_f_${V}_${r}.json" 2>&1)
    echo "decode-$V r$r $(echo "$OUT" | grep '^timing' | tr -s ' ')"
    echo "$OUT" | grep -iE 'error|panic|未知' | head -2
  done
  r=$((r+1))
done
echo "== md5 ==（env-pool 应与 jt4 逐位一致）"
md5sum k_f_*.json 2>/dev/null | sort -k2
