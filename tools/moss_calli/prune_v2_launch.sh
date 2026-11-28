#!/bin/bash
set -euo pipefail
cd /root/Workspace/xy/DiT
export CUDA_VISIBLE_DEVICES=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
exec /usr/local/miniconda3/envs/mosscalli/bin/python -m tools.moss_calli.prune_v2.run --out assets/moss_prune_v2_20261116 --microbatch 8

