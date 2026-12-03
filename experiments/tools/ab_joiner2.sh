#!/system/bin/sh
# joiner 矩阵 A/B：v0=baseline jt1 / v1=baseline jt4 / v2=qg jt1 / v3=qg jt4 /
# v4=qg jt4 abatch / v5=baseline jt1 abatch。decode 口径，$1=对数（默认 8）。
cd /data/local/tmp/xasr || exit 1
P=${1:-8}
run() {
  FLAGS=""
  [ "$3" = "1" ] && FLAGS="--abatch"
  OUT=$(./xasr-cli-pin decode --models /data/local/tmp/$1 --wav ext_easy_60s.wav \
    --ort libonnxruntime.so --threads 4 --join-threads $2 $FLAGS \
    --tail-pad 2.1 --txt /dev/null --dump-tokens k_m_$4_$5.json 2>&1)
  TP=$(dumpsys battery | grep temperature | grep -o '[0-9]*')
  echo "$4 r$5 t$((TP/10))C $(echo "$OUT" | grep -E '^timing' | tr -s ' ')"
  echo "$OUT" | grep -iE 'error|panic' | head -2
}
r=1
while [ "$r" -le "$P" ]; do
  if [ $((r % 2)) -eq 1 ]; then
    run xasr_combo_pkg 1 0 v0 $r; run xasr_combo_pkg 4 0 v1 $r; run xasr_combo_qg 1 0 v2 $r
    run xasr_combo_qg 4 0 v3 $r; run xasr_combo_qg 4 1 v4 $r; run xasr_combo_pkg 1 1 v5 $r
  else
    run xasr_combo_pkg 1 1 v5 $r; run xasr_combo_qg 4 1 v4 $r; run xasr_combo_qg 4 0 v3 $r
    run xasr_combo_qg 1 0 v2 $r; run xasr_combo_pkg 4 0 v1 $r; run xasr_combo_pkg 1 0 v0 $r
  fi
  r=$((r+1))
done
echo "== md5（v0-v3 逐位应相同；v4/v5 自适应批可能不同）=="
md5sum k_m_*_*.json | sort -k2
