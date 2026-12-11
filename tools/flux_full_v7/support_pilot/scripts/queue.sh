#!/usr/bin/env bash
set -euo pipefail
cd /root/Workspace/DiT
PY=/root/miniconda3/envs/flux_klein_clean/bin/python
EVAL_PY=/root/miniconda3/envs/s4_cpu_eval/bin/python
BASE=assets/flux-full
RUN="$BASE/runs/S4_top8_flux_full_100k"
LOG="$BASE/support_ab/queue.log"
mkdir -p "$BASE/support_ab"
exec > >(tee -a "$LOG") 2>&1

echo "[$(date -Is)] queued behind the existing 100k training run"
while :; do
  TRAIN_PIDS="$(pgrep -f '[t]ools.flux_full_v7.train --spec .*continue_100k.json' || true)"
  TRAINER_PID=""
  for PID in $TRAIN_PIDS; do
    ARGS="$(tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null || true)"
    if [[ "$ARGS" == *"tools.flux_full_v7.train --spec"*"continue_100k.json"* ]]; then
      TRAINER_PID="$PID"
      break
    fi
  done
  [[ -n "$TRAINER_PID" ]] || break
  sleep 30
done

if [[ ! -f "$RUN/completion.json" || ! -f "$RUN/checkpoints/0100000.pt.done" ]]; then
  echo "100k training stopped without a complete endpoint; refusing to fork a pilot"
  exit 20
fi
"$PY" - "$RUN" <<'PY'
import json, pathlib, sys
run=pathlib.Path(sys.argv[1])
done=json.loads((run/'checkpoints/0100000.pt.done').read_text())
completion=json.loads((run/'completion.json').read_text())
if done.get('step')!=100000 or done.get('atomic') is not True:
    raise SystemExit(f'invalid published 100k marker: {done}')
if completion.get('step')!=100000 or completion.get('stopped') is not False:
    raise SystemExit(f'100k run did not complete normally: {completion}')
if completion.get('checkpoint_sha256')!=done.get('sha256'):
    raise SystemExit('100k checkpoint marker and completion record disagree')
print(f"verified 100k checkpoint: {done['size']} bytes")
PY

BASELINE="$BASE/cpu_eval_continue/0100000/complete.json"
while [[ ! -f "$BASELINE" ]]; do
  WATCHER_FOUND=0
  for PID in $(pgrep -f '[t]ools.cpu_eval_watch' || true); do
    WATCHER_ARGS="$(tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null || true)"
    if [[ "$WATCHER_ARGS" == *"tools.cpu_eval_watch"*"S4_top8_flux_full_100k"* ]]; then
      WATCHER_FOUND=1
      break
    fi
  done
  if [[ "$WATCHER_FOUND" == 0 ]]; then
    echo "100k watcher is not running; create the comparison baseline on this host"
    mkdir -p "$BASE/support_ab/eval_100k"
    "$EVAL_PY" -u -m tools.flux_full_v7.support_pilot.evaluate \
      --checkpoint "$RUN/checkpoints/0100000.pt" \
      --csv assets/remote96_eval_20261121/eval/eval_test200.csv \
      --out "$BASE/support_ab/eval_100k"
    break
  fi
  echo "[$(date -Is)] waiting for the existing CPU watcher to publish 100k eval200fix"
  sleep 30
done
if [[ -f "$BASELINE" && ! -f "$BASE/support_ab/eval_100k/eval_stdskel_batch.csv" ]]; then
  mkdir -p "$BASE/support_ab/eval_100k"
  cp "$BASE/cpu_eval_continue/0100000/eval_stdskel_batch.csv" \
     "$BASE/support_ab/eval_100k/eval_stdskel_batch.csv"
  cp "$BASELINE" "$BASE/support_ab/eval_100k/complete.json"
fi

while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]]; do
  echo "[$(date -Is)] waiting for 3090 to become idle"
  sleep 30
done

"$PY" -u -m tools.flux_full_v7.support_pilot.prepare
bash tools/flux_full_v7/support_pilot/scripts/start.sh
