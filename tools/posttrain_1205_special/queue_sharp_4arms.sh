#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/Workspace/DiT
PY=/opt/conda/envs/cu121/bin/python
BASE=assets/flux-full
ROOT="$BASE/posttrain_1206"
DATA="$BASE/train_weighted_50k.csv"
LATENTS="$BASE/latents"
SPEC="$BASE/posttrain_1205/std_envelope_pair_spec.json"
PAIR110="$BASE/runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt"
PARENT50="$BASE/runs/S4_top8_flux_full/checkpoints/0050000.pt"
EVAL=assets/remote96_eval_20261121/eval/eval_test200.csv
VAE_POLISH="$BASE/posttrain_1205/decoder_polish_10k/vae_0009000"
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$ROOT/posters"
exec 9>"$BASE/pipeline.lock"
flock -n 9 || { echo "pipeline.lock held" >&2; exit 4; }

run_arm() {
  local name="$1" arm="$2" resume="$3" stop="$4" horizon="$5" lr="$6" unfreeze="$7"
  shift 7
  local run="$BASE/runs/S4_top8_flux_full_posttrain_1206_$name"
  mkdir -p "$run" || return 1
  if [[ ! -f "$run/completion.json" ]]; then
    echo "[$(date -Is)] train $name"
    if ! "$PY" -u tools/posttrain_1205_special/train_sharp_arms.py \
      --arm "$arm" --spec "$SPEC" --resume "$resume" \
      --data-csv "$DATA" --latents-dir "$LATENTS" --run "$run" \
      --stop "$stop" --horizon "$horizon" --warmup 200 --lr "$lr" \
      --unfreeze "$unfreeze" --milestones "$@" > "$run/train.log" 2>&1; then
      echo "[$(date -Is)] TRAIN_FAILED $name" >&2
      return 1
    fi
  fi
  for step in "$@"; do
    local ckpt="$run/checkpoints/$(printf '%07d' "$step").pt"
    local out="$run/gpu_eval_${step}"
    if [[ ! -f "$out/complete.json" ]]; then
      echo "[$(date -Is)] eval $name $step"
      if ! "$PY" -u -m tools.posttrain_1203.evaluate --checkpoint "$ckpt" --csv "$EVAL" --out "$out" > "$run/eval_${step}.log" 2>&1; then
        echo "[$(date -Is)] EVAL_FAILED $name $step" >&2
        return 1
      fi
    fi
  done
}

FAILED=0

# Arm 1: pure latent FFT high-frequency sharpening, full model.
if ! run_arm freq_sharp_pair110 fft "$PAIR110" 115000 5000 2e-5 full 112500 115000; then
  FAILED=1
fi

# Arm 2: positive pixel sharpness + completeness, local unfreeze.
if ! run_arm pixel_sharp_complete pixel "$PAIR110" 115000 5000 3e-5 local 112500 115000; then
  FAILED=1
fi

# Arm 3: LPIPS + EdgeGram + Radon aesthetics, same local scope.
if ! run_arm lpips_aesthetic_struct lpips "$PAIR110" 115000 5000 3e-5 local 112500 115000; then
  FAILED=1
fi

# Arm 4: same FFT objective from the original 50k checkpoint.
PARENT50_OUT="$BASE/runs/S4_top8_flux_full/gpu_eval_50000"
if [[ ! -f "$PARENT50_OUT/complete.json" ]]; then
  echo "[$(date -Is)] eval parent 50k"
  if ! "$PY" -u -m tools.posttrain_1203.evaluate --checkpoint "$PARENT50" --csv "$EVAL" --out "$PARENT50_OUT" > "$BASE/runs/S4_top8_flux_full/eval_50000.log" 2>&1; then
    echo "[$(date -Is)] EVAL_FAILED parent 50k" >&2
    FAILED=1
  fi
fi
if ! run_arm from50k_freq_sharp fft "$PARENT50" 60000 10000 3e-5 full 55000 60000; then
  FAILED=1
fi

# Cross-VAE inference with the latest actually published polished decoder (9k; 10k was interrupted).
for entry in \
  "freq_sharp_pair110:115000" \
  "pixel_sharp_complete:115000" \
  "lpips_aesthetic_struct:115000" \
  "from50k_freq_sharp:60000"; do
  IFS=: read -r name step <<< "$entry"
  run="$BASE/runs/S4_top8_flux_full_posttrain_1206_$name"
  ckpt="$run/checkpoints/$(printf '%07d' "$step").pt"
  out="$run/gpu_eval_${step}_vae9k"
  if [[ ! -f "$ckpt" ]]; then
    echo "[$(date -Is)] CROSS_VAE_SKIP_MISSING_CHECKPOINT $name $step" >&2
    FAILED=1
    continue
  fi
  if [[ ! -f "$out/complete.json" ]]; then
    echo "[$(date -Is)] cross-vae $name $step"
    if ! "$PY" -u -m tools.posttrain_1203.evaluate --checkpoint "$ckpt" --vae-path "$VAE_POLISH" --csv "$EVAL" --out "$out" > "$run/eval_${step}_vae9k.log" 2>&1; then
      echo "[$(date -Is)] CROSS_VAE_FAILED $name $step" >&2
      FAILED=1
    fi
  fi
done

if [[ "$FAILED" -eq 0 ]]; then
  "$PY" -u tools/posttrain_1205_special/render_posters.py
  echo "[$(date -Is)] SHARP_4ARM_QUEUE_COMPLETE"
else
  echo "[$(date -Is)] SHARP_4ARM_QUEUE_COMPLETE_WITH_FAILURES" >&2
  exit 1
fi
