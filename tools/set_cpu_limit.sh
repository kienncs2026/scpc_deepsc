#!/usr/bin/env bash
# Giới hạn số nhân CPU của các job R2 đang chạy (và mọi job con sinh ra sau đó), không cần dừng job.
# Dùng:  bash tools/set_cpu_limit.sh 0-15        (16 nhân đầu)   |   bash tools/set_cpu_limit.sh 0-111  (bỏ giới hạn)
set -u
CPUS="${1:?ví dụ 0-15}"
for p in $(pgrep -f "run_R2.sh|run_suite.py|legacy_unit.py|run_legacy.py"); do
  taskset -a -c -p "$CPUS" "$p" >/dev/null && echo "pid $p -> $CPUS"
done
