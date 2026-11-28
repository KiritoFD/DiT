#!/usr/bin/env bash
# 96 侧：解压代码 + 8书家数据包；建资产目录；核对训练入口
set -u
cd /root/Workspace/xy/DiT || exit 1
echo "== unpack code"
tar xzf DiT_code_20261115.tgz
echo "== unpack selection"
mkdir -p data/selection_8writers && tar xzf selection_8writers.tar.gz -C data/selection_8writers
echo "== dirs"
du -sh src tools configs scripts data/selection_8writers 2>/dev/null
echo "== training entry"
ls -l tools/style_matrix/runtime/train.py
echo "== py312 import check"
/usr/local/miniconda3/envs/py312/bin/python - <<'PY'
import importlib.util
for m in ('torch','diffusers','numpy','PIL','cv2','scipy','tqdm','yaml','lpips','transformers','einops'):
    print(m, 'OK' if importlib.util.find_spec(m) else 'MISSING')
PY
