#!/bin/bash
set -euo pipefail
cd /root/Workspace/DiT
PY=/root/Workspace/DiT-serving-S4/venv/bin/python
test -s runs/stroke_repair/R2/checkpoints/0005000.pt.done
test -s runs/stroke_repair/repair_net/completion.json
for arm in R0 R1 R2; do
  "$PY" tools/stroke_repair/evaluate.py --config "tools/stroke_repair/eval_${arm}.json" > "runs/stroke_repair/eval_${arm}.log" 2>&1
done
"$PY" tools/stroke_repair/evaluate.py --config tools/stroke_repair/eval_repair_parent.json > runs/stroke_repair/eval_repair_parent.log 2>&1
"$PY" tools/stroke_repair/evaluate.py --config tools/stroke_repair/eval_cpu_parent.json > runs/stroke_repair/eval_cpu_parent.log 2>&1
