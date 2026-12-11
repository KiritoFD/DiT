#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/Workspace/DiT
PY=/opt/conda/envs/cu121/bin/python
OUT=assets/flux-full/legacy96_eval_20261207
export PYTHONPATH=/root/Workspace/DiT
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec 9>assets/flux-full/pipeline.lock
flock -n 9 || { echo 'pipeline.lock held' >&2; exit 4; }
CUDA_VISIBLE_DEVICES='' "$PY" -u "$OUT/legacy96_eval.py" --root "$OUT" --prepare
while IFS=$'\t' read -r name panel; do
  run="$OUT/results/$name/$panel"
  mkdir -p "$run"
  echo "[$(date -Is)] START $name $panel"
  "$PY" -u "$OUT/legacy96_eval.py" --root "$OUT" --candidate "$name" --panel "$panel" > "$run/evaluate.log" 2>&1
  echo "[$(date -Is)] DONE $name $panel"
done < "$OUT/evaluation_plan.tsv"
"$PY" -u tools/posttrain_1205_special/summarize_final_random_eval.py --root "$OUT"
echo "[$(date -Is)] LEGACY96_SAME_GRADE_COMPLETE"
