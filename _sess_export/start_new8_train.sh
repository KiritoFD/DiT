#!/usr/bin/env bash
# S4-scratch new8 正式训练（96，tmux 内执行）
# 用户口径：关闭 expandable_segments；入口用 -m 修掉相对导入路径错误；直接起训。
set -u
cd /root/Workspace/xy/DiT || exit 1
unset PYTORCH_CUDA_ALLOC_CONF
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0
PY=/usr/local/miniconda3/envs/py312/bin/python
SPEC=assets/new8_20261115/new8_S4_scratch.json
RUN=assets/new8_20261115/runs/S4_scratch
mkdir -p "$RUN" logs

echo "=== new8 S4 scratch train ==="
date '+%F %T'
echo "spec=$SPEC run=$RUN"
echo "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF-<unset>}"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

$PY -u -m tools.style_matrix.runtime.train \
  --spec "$SPEC" --stop 50000 --run "$RUN" \
  2>&1 | tee -a logs/new8_S4_scratch.log
rc=${PIPESTATUS[0]}
echo "=== train exited rc=$rc ==="
date '+%F %T'
exit "$rc"
