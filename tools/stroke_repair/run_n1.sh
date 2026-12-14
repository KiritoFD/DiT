#!/bin/bash
set -euo pipefail
cd /root/Workspace/DiT
PY=/root/Workspace/DiT-serving-S4/venv/bin/python
test -s runs/stroke_repair/teacher_trajectories/trajectories.npz
"$PY" tools/stroke_repair/train_n0.py --config tools/stroke_repair/N1.json > runs/stroke_repair/N1.log 2>&1
test -s runs/stroke_repair/N1/completion.json
"$PY" tools/stroke_repair/evaluate.py --config tools/stroke_repair/eval_N1.json > runs/stroke_repair/eval_N1.log 2>&1
