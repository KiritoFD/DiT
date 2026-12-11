#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/Workspace/DiT
PY=/opt/conda/envs/cu121/bin/python
BASE=assets/flux-full
OUT="$BASE/final_random_eval_20261206"
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT/results"
exec 9>"$BASE/pipeline.lock"
flock -n 9 || { echo "pipeline.lock held" >&2; exit 4; }

# evaluation_plan.tsv is generated before the queue starts.

while IFS=$'\t' read -r name ckpt set_name csv vae; do
  [[ -n "$name" ]] || continue
  run="$OUT/results/$name/$set_name"
  mkdir -p "$run"
  args=(--checkpoint "$ckpt" --csv "$csv" --out "$run" --set-name "$set_name" --no-poster)
  [[ "$vae" == "-" ]] || args+=(--vae-path "$vae")
  echo "[$(date -Is)] $name $set_name"
  "$PY" -u -m tools.posttrain_1203.evaluate "${args[@]}" > "$run/evaluate.log" 2>&1
  echo "[$(date -Is)] DONE $name $set_name"
done < "$OUT/evaluation_plan.tsv"

"$PY" tools/posttrain_1205_special/summarize_final_random_eval.py --root "$OUT"
echo "[$(date -Is)] FINAL_RANDOM_EVAL_COMPLETE"
