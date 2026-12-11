#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/Workspace/DiT
PY=/opt/conda/envs/cu121/bin/python
BASE=assets/flux-full
SPEC="$BASE/posttrain_1205/std_envelope_pair_spec.json"
PAIR110="$BASE/runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt"
DATA="$BASE/hz_qwen_area_matched_train_20261206/train.csv"
LATENTS="$BASE/hz_qwen_area_matched_train_20261206/latents"
RUN="$BASE/runs/S4_top8_flux_full_posttrain_1206_hz_qwen_area_matched_mix50"
EVAL=assets/remote96_eval_20261121/eval/eval_test200.csv
VAE_POLISH="$BASE/posttrain_1205/decoder_polish_10k/vae_0009000"
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$RUN"
exec 9>"$BASE/pipeline.lock"
flock -n 9 || { echo "pipeline.lock held" >&2; exit 4; }

if [[ ! -f "$RUN/completion.json" ]]; then
  echo "[$(date -Is)] train hz_qwen_area_matched_mix50"
  "$PY" -u tools/posttrain_1205_special/train_sharp_arms.py \
    --arm pixel --spec "$SPEC" --resume "$PAIR110" \
    --data-csv "$DATA" --latents-dir "$LATENTS" --run "$RUN" \
    --stop 115000 --horizon 5000 --warmup 200 --lr 1e-5 \
    --unfreeze local --pair-fraction 0 --t-min 0.02 --t-max 0.30 \
    --aux-count 8 --pixel-weight 1.0 --micro 128 --ckpt-every 1000 \
    --milestones 112500 --log-every 10 > "$RUN/train.log" 2>&1
fi

for step in 112500 115000; do
  ckpt="$RUN/checkpoints/$(printf '%07d' "$step").pt"
  out="$RUN/gpu_eval_${step}"
  if [[ ! -f "$out/complete.json" ]]; then
    echo "[$(date -Is)] eval hz_qwen_area_matched_mix50 $step"
    "$PY" -u -m tools.posttrain_1203.evaluate --checkpoint "$ckpt" --csv "$EVAL" --out "$out" > "$RUN/eval_${step}.log" 2>&1
  fi
done

ckpt="$RUN/checkpoints/0115000.pt"
out="$RUN/gpu_eval_115000_vae9k"
if [[ ! -f "$out/complete.json" ]]; then
  echo "[$(date -Is)] cross-vae hz_qwen_area_matched_mix50 115000"
  "$PY" -u -m tools.posttrain_1203.evaluate --checkpoint "$ckpt" --vae-path "$VAE_POLISH" --csv "$EVAL" --out "$out" > "$RUN/eval_115000_vae9k.log" 2>&1
fi
echo "[$(date -Is)] HZ_QWEN_AREA_MATCHED_QUEUE_COMPLETE"
