#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/Workspace/DiT
PY=/opt/conda/envs/cu121/bin/python
BASE=assets/flux-full
MANIFEST="$BASE/final_random_eval_20261206/checkpoints_manifest.json"
ROOT="$BASE/final_random_eval_20261206/results"
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$ROOT"
exec 9>"$BASE/pipeline.lock"
flock -n 9 || { echo "pipeline.lock held" >&2; exit 4; }

"$PY" -u - <<'PY'
import csv
import json
from pathlib import Path
from tools.posttrain_1205_special.build_final_ckpt_manifest import main

base = Path("assets/flux-full")
manifest = json.loads((base / "final_random_eval_20261206/checkpoints_manifest.json").read_text(encoding="utf-8"))
panels = json.loads((base / "final_random_eval_20261206/panels_manifest.json").read_text(encoding="utf-8"))
for name, record in manifest["candidates"].items():
    for panel, panel_record in panels["panels"].items():
        out = base / "final_random_eval_20261206/results" / name / panel
        out.mkdir(parents=True, exist_ok=True)
        ckpt = Path(record["checkpoint"])
        command = [
            "/opt/conda/envs/cu121/bin/python", "-u", "tools/posttrain_1203/evaluate.py",
            "--checkpoint", str(ckpt),
            "--csv", str(Path(panel_record["path"])),
            "--out", str(out),
            "--set-name", panel,
            "--no-poster",
        ]
        if record["vae"]:
            command.extend(["--vae-path", record["vae"]])
        print(json.dumps({"candidate": name, "panel": panel, "checkpoint": str(ckpt), "out": str(out)}, ensure_ascii=False), flush=True)
        import subprocess
        subprocess.run(command, check=True)
PY
