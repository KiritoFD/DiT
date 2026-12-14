#!/usr/bin/env bash
set -euo pipefail
cd /root/Workspace/DiT-wc-20261211
exec 9>/root/Workspace/DiT/assets/flux-full/pipeline.lock
flock -n 9
PY=/root/Workspace/DiT-serving-S4/venv/bin/python
BASE="$PWD/assets/writer_supervision_top8"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
echo "$(date -Is) cache_start"
"$PY" -u -m tools.writer_classifier.cache_vae --manifest "$BASE/manifests/train.csv" --vae /root/Workspace/DiT/pretrained_models/sd-vae-ft-ema --output "$BASE/vae/train" --batch 4
mkdir -p "$BASE/manifests_cached"
cp "$BASE/manifests/"*.csv "$BASE/manifests_cached/"
cp "$BASE/manifests/"*.json "$BASE/manifests_cached/"
cp "$BASE/vae/train/manifest.csv" "$BASE/manifests_cached/train.csv"
echo "$(date -Is) classifier_rank20_start"
"$PY" -u -m tools.writer_classifier.train --config "$BASE/specs/rank20.json"
"$PY" -u -m tools.writer_classifier.evaluate --checkpoint "$BASE/runs/rank20/best.pt" --manifest-dir "$BASE/manifests_cached" --output "$BASE/reports/rank20.json"
echo "$(date -Is) classifier_ce_start"
"$PY" -u -m tools.writer_classifier.train --config "$BASE/specs/ce.json"
"$PY" -u -m tools.writer_classifier.evaluate --checkpoint "$BASE/runs/ce/best.pt" --manifest-dir "$BASE/manifests_cached" --output "$BASE/reports/ce.json"
echo "$(date -Is) classifiers_complete_generator_admission_pending"
