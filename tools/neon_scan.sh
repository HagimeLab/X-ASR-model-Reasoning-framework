#!/system/bin/sh
# 逐核 NEON 吞吐扫描：验证 taskset 绑核生效 + 读实时频率
cd /data/local/tmp/xasr || exit 1
c=0
while [ "$c" -le 7 ]; do
  mask=$(printf '%x' $((1 << c)))
  echo "== cpu$c mask=$mask =="
  taskset "$mask" sh -c 'grep Cpus_allowed_list /proc/self/status; ./neon_bench 5000000'
  printf "cur_freq: "
  cat "/sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq"
  c=$((c + 1))
done