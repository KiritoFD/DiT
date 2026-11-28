#!/usr/bin/env bash
set -euo pipefail
export HTTP_PROXY=socks5h://127.0.0.1:18990 HTTPS_PROXY=socks5h://127.0.0.1:18990 ALL_PROXY=socks5h://127.0.0.1:18990
job=/root/Workspace/jdj/flux_clean
runtime=/root/miniconda3/envs/flux_klein_clean
mkdir -p "$job/output"
trap 'printf "{\"state\":\"failed_setup\"}\n" > "$job/output/status.json"' ERR
printf '{"state":"creating_conda_env","environment":"flux_klein_clean"}\n' > "$job/output/status.json"
if [ ! -x "$runtime/bin/python" ]; then
  CONDA_NO_PLUGINS=true CONDA_SOLVER=classic /root/miniconda3/bin/conda create -y --prefix "$runtime" --clone /root/miniconda3 --offline
fi
printf '{"state":"installing","environment":"flux_klein_clean"}\n' > "$job/output/status.json"
"$runtime/bin/python" -m pip install --no-index /tmp/PySocks-1.7.1-py3-none-any.whl
"$runtime/bin/python" -m pip install torch==2.7.1 'diffusers>=0.37' 'transformers>=4.56,<5' accelerate pillow numpy sentencepiece -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 120 --retries 3
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
"$runtime/bin/python" -u "$job/run.py" --mode benchmark
