#!/usr/bin/env bash
set -euo pipefail
cd /root/Workspace/DiT
PY=/root/miniconda3/envs/flux_klein_clean/bin/python
EVAL_PY=/root/miniconda3/envs/s4_cpu_eval/bin/python
BASE=assets/flux-full
CKPT="$BASE/runs/S4_top8_flux_full_100k/checkpoints/0100000.pt"
exec 9>"$BASE/pipeline.lock"
flock 9

if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]; then
  echo "Another CUDA process is using the 3090; refusing to start." >&2
  nvidia-smi
  exit 5
fi

for ARM in slotcell_a1_control slotcell_a05_treat; do
  SPEC="$BASE/support_ab/$ARM.json"
  RUN="$BASE/runs/S4_top8_flux_full_$ARM"
  mkdir -p "$BASE/support_ab" "$RUN/cpu_eval"
  if [[ ! -f "$SPEC" || ! -f "$CKPT.done" ]]; then
    echo "Missing sealed spec or verified source endpoint: $ARM" >&2
    exit 2
  fi
  "$PY" - "$SPEC" "$ARM" "$CKPT" <<'PY'
import json, pathlib, sys
spec=json.loads(pathlib.Path(sys.argv[1]).read_text())
arm, ckpt=sys.argv[2:]
identity=spec['identity']
if spec['arm'] != arm or spec['initialization'] != 'resume':
    raise SystemExit(f'{arm}: spec is not sealed as a resume arm')
if identity['initialization'] != 'resume' or pathlib.Path(identity['resume_checkpoint']).resolve() != pathlib.Path(ckpt).resolve():
    raise SystemExit(f'{arm}: identity does not name the verified source checkpoint')
if identity['resume_checkpoint_sha256'] != json.loads(pathlib.Path(ckpt + '.done').read_text())['sha256']:
    raise SystemExit(f'{arm}: source checkpoint digest mismatch')
if pathlib.Path(spec['source']).resolve() != pathlib.Path(ckpt).resolve():
    raise SystemExit(f'{arm}: source checkpoint mismatch')
run=pathlib.Path(spec['config']['output'])
old=run/'identity.json'
if old.exists():
    prior=json.loads(old.read_text())
    if prior['study'] != identity['study'] or prior['arm'] != arm:
        raise SystemExit(f'{arm}: refusing to overwrite unrelated/legacy run identity')
PY
  while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]; do
    echo "[$(date -Is)] waiting for 3090 before arm $ARM"
    sleep 30
  done
  if [[ -f "$RUN/completion.json" ]]; then
    "$PY" - "$RUN/completion.json" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
if d.get('step')!=103000 or d.get('stopped') is not False:
    raise SystemExit(f'Invalid prior completion record: {d}')
PY
    echo "verified completed arm: $ARM"
    continue
  fi
  if [[ ! -f "$RUN/identity.json" && ( -f "$RUN/checkpoints/0100000.pt" || -f "$RUN/checkpoints/0100000.pt.done" ) ]]; then
    echo "Found incomplete initial checkpoint write for $ARM; waiting until it is stable"
    while [[ ! -f "$RUN/checkpoints/0100000.pt.done" ]]; do sleep 5; done
  fi
  RESUME="$CKPT"
  BEST_STEP=100000
  for PUBLISHED in "$RUN"/checkpoints/*.pt.done; do
    [[ -e "$PUBLISHED" ]] || continue
    CANDIDATE="${PUBLISHED%.done}"
    CANDIDATE_STEP="$(basename "$CANDIDATE" .pt)"
    CANDIDATE_STEP="$((10#$CANDIDATE_STEP))"
    if (( CANDIDATE_STEP > BEST_STEP )); then
      BEST_STEP="$CANDIDATE_STEP"
      RESUME="$CANDIDATE"
    fi
  done
  if [[ "$RESUME" != "$CKPT" ]]; then
    echo "resuming $ARM from its newest published checkpoint: $RESUME"
  else
    echo "starting $ARM from $CKPT through step 103000"
  fi
  "$PY" -u -m tools.flux_full_v7.support_pilot.train --spec "$SPEC" \
    --resume "$RESUME" --stop 103000 --run "$RUN" \
    > "$RUN/train.log" 2>&1
  "$PY" - "$RUN" <<'PY'
import json, pathlib, sys
run=pathlib.Path(sys.argv[1])
p=run/'completion.json'
if not p.is_file(): raise SystemExit(f'missing completion record: {p}')
d=json.loads(p.read_text())
if d.get('step')!=103000 or d.get('stopped') is not False:
    raise SystemExit(f'arm did not finish its contract: {d}')
print(json.dumps(d,ensure_ascii=False))
PY
done
for entry in "100000:$BASE/runs/S4_top8_flux_full_100k/checkpoints/0100000.pt:$BASE/support_ab/eval_100k" \
             "103000:$BASE/runs/S4_top8_flux_full_slotcell_a1_control/checkpoints/0103000.pt:$BASE/support_ab/eval_control_103k" \
             "103000:$BASE/runs/S4_top8_flux_full_slotcell_a05_treat/checkpoints/0103000.pt:$BASE/support_ab/eval_sqrt_103k"; do
  IFS=: read -r STEP CHECKPOINT EVAL_OUT <<< "$entry"
  mkdir -p "$EVAL_OUT"
  if [[ ! -f "$EVAL_OUT/complete.json" ]]; then
    "$EVAL_PY" -u -m tools.flux_full_v7.support_pilot.evaluate \
      --checkpoint "$CHECKPOINT" \
      --csv assets/remote96_eval_20261121/eval/eval_test200.csv \
      --out "$EVAL_OUT"
  fi
done
"$EVAL_PY" -u -m tools.flux_full_v7.support_pilot.compare
echo "support A/B training complete"
