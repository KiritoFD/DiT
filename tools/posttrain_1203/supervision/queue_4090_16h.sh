#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/Workspace/DiT
PY=/opt/conda/envs/cu121/bin/python
BASE=assets/flux-full
ROOT="$BASE/posttrain_1205"
PARENT="$BASE/runs/S4_top8_flux_full_100k/checkpoints/0100000.pt"
EVAL=assets/remote96_eval_20261121/eval/eval_test200.csv

export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$ROOT"
exec 9>"$BASE/pipeline.lock"
flock -n 9 || { echo "pipeline.lock held; refusing duplicate queue" >&2; exit 4; }

status() {
  "$PY" - "$ROOT/queue_status.json" "$1" "${2:-}" <<'PY'
import datetime, json, os, sys
from pathlib import Path
p, stage, detail = sys.argv[1:]
doc = dict(stage=stage, detail=detail, updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
tmp = Path(p).with_suffix(".json.tmp")
tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
os.replace(tmp, p)
PY
}

[[ "$(nvidia-smi --id=0 --query-gpu=name --format=csv,noheader)" == *'4090'* ]]

status prepare_specs
"$PY" -u tools/posttrain_1203/supervision/prepare_4090_study.py

# Arm 1A: std_envelope (100k -> 110k)
ARM=std_envelope
RUN="$BASE/runs/S4_top8_flux_full_posttrain_1205_$ARM"
if [[ ! -f "$RUN/completion.json" ]]; then
  status "train_$ARM" "100k->110k"
  "$PY" -u tools/posttrain_1203/supervision/train_arm.py --config "$ROOT/${ARM}_config.json" > "$ROOT/${ARM}_train.log" 2>&1
fi
for STEP in 103000 110000; do
  CKPT="$RUN/checkpoints/$(printf '%07d' "$STEP").pt"
  OUT="$RUN/gpu_eval_${STEP}"
  if [[ -f "$CKPT" && ! -f "$OUT/complete.json" ]]; then
    status "eval_${ARM}_${STEP}" "$OUT"
    "$PY" -u -m tools.posttrain_1203.evaluate --checkpoint "$CKPT" --csv "$EVAL" --out "$OUT" > "$ROOT/eval_${ARM}_${STEP}.log" 2>&1
  fi
done

# Arm 1B: std_envelope_pair (100k -> 110k)
ARM=std_envelope_pair
RUN="$BASE/runs/S4_top8_flux_full_posttrain_1205_$ARM"
if [[ ! -f "$RUN/completion.json" ]]; then
  status "train_$ARM" "100k->110k"
  "$PY" -u tools/posttrain_1203/supervision/train_arm.py --config "$ROOT/${ARM}_config.json" > "$ROOT/${ARM}_train.log" 2>&1
fi
for STEP in 103000 110000; do
  CKPT="$RUN/checkpoints/$(printf '%07d' "$STEP").pt"
  OUT="$RUN/gpu_eval_${STEP}"
  if [[ -f "$CKPT" && ! -f "$OUT/complete.json" ]]; then
    status "eval_${ARM}_${STEP}" "$OUT"
    "$PY" -u -m tools.posttrain_1203.evaluate --checkpoint "$CKPT" --csv "$EVAL" --out "$OUT" > "$ROOT/eval_${ARM}_${STEP}.log" 2>&1
  fi
done

# Arm 4: decoder_polish (frozen 100k U-Net, 10k steps)
DEC_OUT="$ROOT/decoder_polish_10k"
if [[ ! -f "$DEC_OUT/contract_check.json" ]]; then
  status "train_decoder_polish" "0->10k"
  "$PY" -u tools/posttrain_1203/supervision/train_decoder_polish.py \
    --parent "$PARENT" --out "$DEC_OUT" --steps 10000 --save-every 3000 --batch 8 --accum 4 --lr 1e-5 \
    > "$ROOT/decoder_polish_train.log" 2>&1
fi
for VSTEP in 3000 10000; do
  VDIR="$DEC_OUT/vae_$(printf '%07d' "$VSTEP")"
  OUT="$DEC_OUT/gpu_eval_${VSTEP}"
  if [[ -d "$VDIR" && ! -f "$OUT/complete.json" ]]; then
    status "eval_decoder_polish_${VSTEP}" "$OUT"
    "$PY" -u -m tools.posttrain_1203.evaluate --checkpoint "$PARENT" --vae-path "$VDIR" --csv "$EVAL" --out "$OUT" > "$ROOT/eval_decoder_polish_${VSTEP}.log" 2>&1
  fi
done

# Arm 2: mass_ortho_mid (100k -> 110k, t in [0.25, 0.65])
ARM=mass_ortho_mid
RUN="$BASE/runs/S4_top8_flux_full_posttrain_1205_$ARM"
if [[ ! -f "$RUN/completion.json" ]]; then
  status "train_$ARM" "100k->110k"
  "$PY" -u tools/posttrain_1203/supervision/train_arm.py --config "$ROOT/${ARM}_config.json" > "$ROOT/${ARM}_train.log" 2>&1
fi
for STEP in 103000 110000; do
  CKPT="$RUN/checkpoints/$(printf '%07d' "$STEP").pt"
  OUT="$RUN/gpu_eval_${STEP}"
  if [[ -f "$CKPT" && ! -f "$OUT/complete.json" ]]; then
    status "eval_${ARM}_${STEP}" "$OUT"
    "$PY" -u -m tools.posttrain_1203.evaluate --checkpoint "$CKPT" --csv "$EVAL" --out "$OUT" > "$ROOT/eval_${ARM}_${STEP}.log" 2>&1
  fi
done

status complete "all_4_arms_10k_done"
echo "QUEUE_4090_16H_COMPLETE"
