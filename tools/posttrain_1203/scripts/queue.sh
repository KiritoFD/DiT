#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/Workspace/DiT
PY=/root/miniconda3/envs/flux_klein_clean/bin/python
EVAL_PY=/root/miniconda3/envs/s4_cpu_eval/bin/python
BASE=assets/flux-full
ROOT="$BASE/posttrain_1203"
PARENT="$BASE/runs/S4_top8_flux_full_100k/checkpoints/0100000.pt"
EVAL=assets/remote96_eval_20261121/eval/eval_test200.csv
export CUDA_VISIBLE_DEVICES=0
mkdir -p "$ROOT"
exec 9>"$BASE/pipeline.lock"
flock -n 9 || { echo 'Another experiment owns pipeline.lock; refusing duplicate queue.' >&2; exit 4; }
ARM= CHILD_PID=0
status() {
  "$PY" - "$ROOT/status.json" "$1" "$ARM" "$CHILD_PID" "$$" "${2:-}" <<'PY'
import datetime,json,os,sys
from pathlib import Path
path,state,arm,pid,queue_pid,code=sys.argv[1:]
record=dict(state=state,arm=arm,pid=int(pid) or None,queue_pid=int(queue_pid),
            updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
if code: record['exit_code']=int(code)
target=Path(path); temp=target.with_suffix('.json.tmp')
temp.write_text(json.dumps(record,indent=2)); os.replace(temp,target)
PY
}
failed() { local rc=$?; trap - ERR; status failed "$rc"; echo "Queue failed: arm=$ARM code=$rc" >&2; exit "$rc"; }
interrupted() {
  trap - TERM INT
  if (( CHILD_PID )); then kill -TERM "$CHILD_PID"; if wait "$CHILD_PID"; then :; else echo "Child stopped: $?" >&2; fi; fi
  CHILD_PID=0; status interrupted 75; exit 75
}
trap failed ERR
trap interrupted TERM INT
run_child() {
  local phase=$1 log=$2 rc; shift 2
  "$@" >> "$log" 2>&1 & CHILD_PID=$!
  status "$phase"
  if wait "$CHILD_PID"; then CHILD_PID=0; status "${phase}_complete"; return; else rc=$?; fi
  CHILD_PID=0
  if (( rc == 75 )); then status interrupted "$rc"; else status failed "$rc"; fi
  echo "$phase stopped: arm=$ARM code=$rc; inspect $log and rerun to resume." >&2
  exit "$rc"
}
wait_gpu() {
  local pids
  pids="$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader)"
  while [[ -n "${pids//[[:space:]]/}" ]]; do
    status waiting_gpu; echo "[$(date -Is)] waiting for 3090: $ARM"
    sleep 30
    pids="$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader)"
  done
}
resolve_resume() {
  "$PY" - "$RUN" "$PARENT" "$ROOT/$ARM.json" <<'PY'
import json,sys
from pathlib import Path
run,parent,spec=map(Path,sys.argv[1:]); identity=json.loads(spec.read_text())['identity']
if (run/'identity.json').exists() and json.loads((run/'identity.json').read_text())!=identity:
    raise ValueError(f'Foreign run identity: {run}')
def published(path):
    marker=json.loads(path.with_suffix('.pt.done').read_text())
    if marker['atomic'] is not True or marker['step']!=int(path.stem) or marker['size']!=path.stat().st_size:
        raise ValueError(f'Invalid checkpoint publication: {path}')
    return marker
if (run/'completion.json').exists():
    complete=json.loads((run/'completion.json').read_text())
    if complete['step']==103000 and complete['stopped'] is False:
        endpoint=run/'checkpoints/0103000.pt'; marker=published(endpoint)
        if complete['checkpoint_sha256']!=marker['sha256'] or Path(complete['checkpoint']).resolve()!=endpoint.resolve():
            raise ValueError(f'Completion and checkpoint disagree: {run}')
        print('COMPLETE'); raise SystemExit
paths=sorted(p.with_suffix('') for p in (run/'checkpoints').glob('*.pt.done') if int(p.name.split('.')[0])>100000)
latest=paths[-1] if paths else parent
published(latest)
if int(latest.stem)>=103000: raise ValueError(f'Endpoint lacks normal completion; inspect {run}')
print(latest)
PY
}
[[ "$(nvidia-smi --id=0 --query-gpu=name --format=csv,noheader)" == *'RTX 3090'* ]]
status preparing
run_child preparing_foreground "$ROOT/prepare.log" "$PY" -m tools.posttrain_1203.foreground --csv "$BASE/train_weighted_50k.csv" --cache "$ROOT/foreground_occupancy_32.npz" --workers 12
run_child preparing_study "$ROOT/prepare_study.log" "$PY" -m tools.posttrain_1203.prepare_study
for ARM in control foreground_alpha2; do
  RUN="$BASE/runs/S4_top8_flux_full_posttrain_1203_$ARM"
  RESUME="$(resolve_resume)"
  if [[ "$RESUME" == COMPLETE ]]; then status arm_complete; continue; fi
  mkdir -p "$RUN"; wait_gpu
  run_child training "$RUN/train.log" "$PY" -u -m tools.posttrain_1203.train.train --config "$ROOT/${ARM}_config.json" --resume "$RESUME"
  [[ "$(resolve_resume)" == COMPLETE ]]
done
for ARM in parent control foreground_alpha2; do
  if [[ "$ARM" == parent ]]; then CHECKPOINT="$PARENT"; OUT="$ROOT/eval_100k"; else
    RUN="$BASE/runs/S4_top8_flux_full_posttrain_1203_$ARM"; CHECKPOINT="$RUN/checkpoints/0103000.pt"; OUT="$RUN/gpu_eval_103k"
  fi
  wait_gpu
  run_child evaluating "$ROOT/eval_${ARM}.log" "$EVAL_PY" -u -m tools.posttrain_1203.evaluate --checkpoint "$CHECKPOINT" --csv "$EVAL" --out "$OUT"
done
ARM=all
run_child comparing "$ROOT/compare.log" env CUDA_VISIBLE_DEVICES= "$EVAL_PY" -m tools.posttrain_1203.compare \
  --parent "$ROOT/eval_100k/eval_stdskel_batch.csv" \
  --control "$BASE/runs/S4_top8_flux_full_posttrain_1203_control/gpu_eval_103k/eval_stdskel_batch.csv" \
  --treatment "$BASE/runs/S4_top8_flux_full_posttrain_1203_foreground_alpha2/gpu_eval_103k/eval_stdskel_batch.csv" --out "$ROOT/results.json"
status complete
echo 'posttrain_1203 complete'
