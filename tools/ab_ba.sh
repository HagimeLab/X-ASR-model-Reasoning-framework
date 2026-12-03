#!/system/bin/sh
# 改动前(before=HEAD 基线) vs 改动后(pin=当前工作区，默认参数) 对照。
# decode 8 对：fbank/enc/tokens 三份 dump 逐位；track 8 对：字幕 JSON md5 + rtf。
cd /data/local/tmp/xasr || exit 1
P=${1:-8}
MODELS=/data/local/tmp/xasr_combo_pkg
run_dec() { # $1=tag $2=binary
  OUT=$(./xasr-cli-$2 decode --models $MODELS --wav ext_easy_60s.wav \
    --ort libonnxruntime.so --threads 4 --tail-pad 2.1 --txt /dev/null \
    --dump-fbank "k_ba_fb_$1.bin" --dump-enc "k_ba_en_$1.bin" \
    --dump-tokens "k_ba_tk_$1.json" 2>&1)
  echo "dec-$1 $(echo "$OUT" | grep '^timing' | tr -s ' ')"
  echo "$OUT" | grep -viE '^timing' | head -2
}
run_trk() { # $1=tag $2=binary
  OUT=$(./xasr-cli-$2 track --models $MODELS --wav ext_easy_60s.wav \
    --ort libonnxruntime.so --threads 4 --tail-pad 2.1 --txt "k_ba_tr_$1.json" 2>&1)
  echo "trk-$1 $(echo "$OUT" | grep -E '^timing|^rtf' | tr '\n' ' ' | tr -s ' ')"
  echo "$OUT" | grep -viE '^timing|^rtf' | head -2
}
r=1
while [ "$r" -le "$P" ]; do
  if [ $((r % 2)) -eq 1 ]; then F=before; S=pin; else F=pin; S=before; fi
  run_dec "b_$r" before; run_dec "a_$r" pin
  r=$((r+1))
done
r=1
while [ "$r" -le "$P" ]; do
  if [ $((r % 2)) -eq 1 ]; then F=before; S=pin; else F=pin; S=before; fi
  run_trk "before_$r" before; run_trk "after_$r" pin
  r=$((r+1))
done
echo "== fbank/enc/tokens md5（同 r 的 b/a 必须一致）=="
md5sum k_ba_fb_*.bin k_ba_en_*.bin k_ba_tk_*.json | sort -k2
echo "== track JSON md5（同 r 成对一致）=="
md5sum k_ba_tr_*.json | sort -k2
