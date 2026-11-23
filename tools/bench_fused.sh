#!/system/bin/sh
# Swoosh 融合 A/B：同一新二进制 xasr-cli-fused + 同一 production ort .so，
# 基线 xasr_sim（原 encoder）vs 融合 xasr_fused（4 conv SwooshR 簇替换）。
# 60s 音频、4 线程、补尾 2.1s，交替 3 轮抵消后台漂移。
cd /data/local/tmp/xasr || exit 1
ORT=${1:-libonnxruntime.so}
R=${2:-3}
r=1
while [ "$r" -le "$R" ]; do
  echo "== base round$r =="
  ./xasr-cli-fused decode --models /data/local/tmp/xasr_sim --wav ext_easy_60s.wav --ort "$ORT" --threads 4 --tail-pad 2.1 --txt "k_fbase_$r.txt" --dump-tokens "k_fbase_$r.json" 2>&1 | grep -E 'timing|rtf|tokens|rss|error|Error'
  echo "== fused round$r =="
  ./xasr-cli-fused decode --models /data/local/tmp/xasr_fused --wav ext_easy_60s.wav --ort "$ORT" --threads 4 --tail-pad 2.1 --txt "k_ffused_$r.txt" --dump-tokens "k_ffused_$r.json" 2>&1 | grep -E 'timing|rtf|tokens|rss|error|Error'
  r=$((r+1))
done