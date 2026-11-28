#!/usr/bin/env bash
set -euo pipefail
cd /root/Workspace/DiT
PY=/root/miniconda3/envs/flux_klein_clean/bin/python
OUT=/root/Workspace/DiT/assets/top8_clean_v5_train_20261128
exec 9>"$OUT/pipeline.lock"
flock -n 9
"$PY" -u -m tools.top8_clean_v5_train.cache
"$PY" - <<'PY'
import json
from pathlib import Path
out=Path('/root/Workspace/DiT/assets/top8_clean_v5_train_20261128')
spec=json.loads((out/'spec.json').read_text())
(out/'resume_path.txt').write_text(spec['source'])
(out/'stop_step.txt').write_text(str(spec['config']['max_steps']))
PY
exec "$PY" -u -m tools.top8_clean_v5_train.train \
    --spec "$OUT/spec.json" --resume "$(cat "$OUT/resume_path.txt")" \
    --stop "$(cat "$OUT/stop_step.txt")" --run "$OUT/runs/S4_top8_clean_v5"
