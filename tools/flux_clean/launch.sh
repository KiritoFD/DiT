#!/usr/bin/env bash
set -euo pipefail
job=/root/Workspace/jdj/flux_clean
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nohup /root/miniconda3/envs/flux_klein_clean/bin/python -u "$job/run.py" --mode full --uniform-cached > "$job/full.log" 2>&1 < /dev/null &
echo launched
