#!/usr/bin/env bash
set -euo pipefail
export HTTP_PROXY=socks5h://127.0.0.1:18990
export HTTPS_PROXY=socks5h://127.0.0.1:18990
export ALL_PROXY=socks5h://127.0.0.1:18990
job=/root/Workspace/models/FLUX.2-klein-4B_download
venv=/root/Workspace/models/.modelscope-download-env
mkdir -p "$job"
trap 'printf "failed\n" > "$job/status.txt"' ERR
printf 'installing\n' > "$job/status.txt"
if [ ! -x "$venv/bin/python" ]; then
  /root/miniconda3/bin/python -m venv "$venv"
fi
"$venv/bin/python" -m pip install -q modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 20 --retries 2
printf 'downloading\n' > "$job/status.txt"
"$venv/bin/modelscope" download --model black-forest-labs/FLUX.2-klein-4B --local_dir /root/Workspace/models/FLUX.2-klein-4B
printf 'complete\n' > "$job/status.txt"
