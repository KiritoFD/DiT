#!/bin/bash
set -euo pipefail
cd /root/Workspace/DiT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/root/Workspace/DiT-serving-S4/venv/bin/python
while pgrep -f '^/root/Workspace/DiT-serving-S4/venv/bin/python tools/stroke_repair/train.py --config tools/stroke_repair/R0.json$' >/dev/null; do
  sleep 60
done
test -s runs/stroke_repair/R0/checkpoints/0005000.pt.done
$PY tools/stroke_repair/train.py --config tools/stroke_repair/R1.json > runs/stroke_repair/R1.log 2>&1
$PY tools/stroke_repair/train.py --config tools/stroke_repair/R2.json > runs/stroke_repair/R2.log 2>&1
