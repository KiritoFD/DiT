#!/usr/bin/env bash
set -euo pipefail
cd /root/Workspace/DiT
OUT=assets/top8_merged_20261127/cpu_eval
mkdir -p "$OUT"
nohup nice -n 19 ionice -c 3 taskset -c 0-9,20-29 \
  /root/miniconda3/envs/s4_cpu_eval/bin/python -u -m tools.cpu_eval_watch \
  --run assets/top8_merged_20261127/runs/S4_top8_merged \
  --csv assets/remote96_eval_20261121/eval/eval_test200.csv \
  --out "$OUT" > "$OUT/worker.log" 2>&1 < /dev/null &
echo "CPU eval PID: $!"
