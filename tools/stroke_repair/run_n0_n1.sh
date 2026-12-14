#!/bin/bash
set -euo pipefail
cd /root/Workspace/DiT
PY=/root/Workspace/DiT-serving-S4/venv/bin/python
while pgrep -f '[t]rain_n0.py --config tools/stroke_repair/N0.json' >/dev/null; do sleep 60; done
test -s runs/stroke_repair/N0/completion.json
"$PY" tools/stroke_repair/evaluate.py --config tools/stroke_repair/eval_N0.json > runs/stroke_repair/eval_N0.log 2>&1
"$PY" tools/stroke_repair/repair_net_v2.py --config tools/stroke_repair/repair_net_v2_fixed.json > runs/stroke_repair/repair_net_v2_fixed.log 2>&1
"$PY" tools/stroke_repair/evaluate.py --config tools/stroke_repair/eval_repair_v2_fixed.json > runs/stroke_repair/eval_repair_v2_fixed.log 2>&1
"$PY" tools/stroke_repair/build_teacher_trajectories.py > runs/stroke_repair/teacher_trajectories.log 2>&1
"$PY" tools/stroke_repair/select_teacher_trajectories.py > runs/stroke_repair/select_teacher_trajectories.log 2>&1
test -s runs/stroke_repair/teacher_trajectories/trajectories.npz
echo "Teacher trajectory panel ready for direct review; N1 has not started."
