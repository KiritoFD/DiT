#!/bin/bash
set -euo pipefail
cd /root/Workspace/DiT
PY=/root/Workspace/DiT-serving-S4/venv/bin/python
while pgrep -f '^bash tools/stroke_repair/stage2.sh$' >/dev/null; do
  sleep 60
done
test -s runs/stroke_repair/eval_repair_parent/summary.json
$PY tools/stroke_repair/evaluate.py --config tools/stroke_repair/eval_cpu_parent.json > runs/stroke_repair/eval_cpu_parent.log 2>&1
