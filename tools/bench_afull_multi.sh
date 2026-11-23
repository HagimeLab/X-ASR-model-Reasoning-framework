#!/system/bin/sh
# A 方案多输入精度稳定性验收：对每条 wav 交替跑 base(xasr_sim) / afull(xasr_afull)，dump token。
# 用法：sh bench_afull_multi.sh [ort_so]
cd /data/local/tmp/xasr || exit 1
ORT=${1:-libonnxruntime.so}
for tag in ext_kali v3_60 v4_60 e_crop10_40 e_crop20_60 e_noise e_gain05; do
  echo "== base $tag =="
  ./xasr-cli-fused decode --models /data/local/tmp/xasr_sim --wav "$tag.wav" --ort "$ORT" --threads 4 --tail-pad 2.1 --dump-tokens "m_b_$tag.json" 2>&1 | grep -E 'timing|tokens|error|Error'
  echo "== afull $tag =="
  ./xasr-cli-fused decode --models /data/local/tmp/xasr_afull --wav "$tag.wav" --ort "$ORT" --threads 4 --tail-pad 2.1 --dump-tokens "m_a_$tag.json" 2>&1 | grep -E 'timing|tokens|error|Error'
done