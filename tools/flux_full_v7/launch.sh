#!/usr/bin/env bash
set -euo pipefail
cd /root/Workspace/DiT
PY=/root/miniconda3/envs/flux_klein_clean/bin/python
OUT=/root/Workspace/DiT/assets/flux-full
exec 9>"$OUT/pipeline.lock"
flock -n 9
exec "$PY" -u -m tools.pure_clean_v6.train \
    --spec "$OUT/spec.json" --stop 50000 --run "$OUT/runs/S4_top8_flux_full"
