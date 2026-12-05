#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/Workspace/DiT
AUDIT=$ROOT/data_audit
V2=$AUDIT/deep_clean_v2
PY=/root/miniconda3/envs/s4_cpu_eval/bin/python
PAIR_PID=${1:?pair PID required}

export ROOT AUDIT V2 PY
tail --pid="$PAIR_PID" -f /dev/null

"$PY" - <<'PY'
import os
import numpy as np
v2 = os.environ["V2"]
z = np.load(f"{v2}/g3_vlm_pair_full.npz", allow_pickle=False)
idx = np.load(f"{v2}/g3a_vlm_pair_indices.npy", allow_pickle=False)
assert np.array_equal(z["row_idx"], idx)
assert z["scores"].shape == (len(idx), 5)
assert np.isfinite(z["scores"]).all()
assert list(z["axis_names"]) == ["D_logodds", "B_logodds", "P_logodds", "U_logodds", "Q_grade"]
print(f"pair audit validated: {len(idx)} rows", flush=True)
PY

flock -n "$ROOT/assets/flux-full/pipeline.lock" bash -c '
set -euo pipefail
"$PY" -u "$AUDIT/scripts/g3_qwen3vl_judge.py" \
  --mode trio \
  --indices-npy "$V2/g4a_restored_ok_indices.npy" \
  --cand1-dir "$V2/restored_v2_candidates" \
  --out-npz "$V2/g3_vlm_trio_full.npz" \
  --batch 12 --workers 8 --img-size 224 --save-every 2000
"$PY" -u "$AUDIT/scripts/v2/g3c_vlm_surrogate.py" \
  --vlm-npz "$V2/g3_vlm_pair_full.npz" \
  --out-prefix "$V2/g3c_surrogate"
'
