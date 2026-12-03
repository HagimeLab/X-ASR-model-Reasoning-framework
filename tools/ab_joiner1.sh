#!/system/bin/sh
# joiner A/B 第 1 轮：baseline(xasr_combo_pkg) vs QGemm(xasr_combo_qg)，decode 口径。
# 交替 $1 对；每轮 dump-tokens 并 md5 —— 两模型逐位则每对两个 md5 相同。
# 用法: sh ab_joiner1.sh [pairs] [threads]
cd /data/local/tmp/xasr || exit 1
P=${1:-10}
T=${2:-4}
r=1
while [ "$r" -le "$P" ]; do
  if [ $((r % 2)) -eq 1 ]; then A=xasr_combo_pkg; B=xasr_combo_qg; else A=xasr_combo_qg; B=xasr_combo_pkg; fi
  for M in $A $B; do
    OUT=$(./xasr-cli-pin decode --models /data/local/tmp/$M --wav ext_easy_60s.wav \
      --ort libonnxruntime.so --threads $T --tail-pad 2.1 \
      --txt /dev/null --dump-tokens k_j_$M _$r.json 2>&1)
    echo "r$r $M $(echo "$OUT" | grep -E '^timing' | tr -s ' ')"
    echo "$OUT" | grep -i qgemm | head -3
  done
  r=$((r+1))
done
echo "== md5 (同 r 两行相同 = 逐位) =="
md5sum k_j_xasr_combo_*_*.json | sort -k2
