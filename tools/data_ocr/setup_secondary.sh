#!/usr/bin/env bash
set -euo pipefail
export HTTP_PROXY=socks5h://127.0.0.1:18990 HTTPS_PROXY=socks5h://127.0.0.1:18990 ALL_PROXY=socks5h://127.0.0.1:18990
job=/root/Workspace/jdj/ocr_secondary
mkdir -p "$job/assets" "$job/full"
trap 'printf "{\"state\":\"failed_setup\"}\n" > "$job/full/status.json"' ERR
printf '{"state":"preparing"}\n' > "$job/full/status.json"
if [ ! -x "$job/env/bin/python" ]; then
  /root/miniconda3/envs/torchbase/bin/python -m venv --system-site-packages "$job/env"
fi
"$job/env/bin/python" -m pip install --no-index /tmp/PySocks-1.7.1-py3-none-any.whl
"$job/env/bin/python" -m pip install 'numpy<2' onnxruntime-gpu==1.18.0 opencc-python-reimplemented -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 120 --retries 3 --no-cache-dir
/root/Workspace/models/.modelscope-download-env/bin/python - <<'PY'
import hashlib
from pathlib import Path
import requests
p=Path('/root/Workspace/jdj/ocr_secondary/assets/ch_PP-OCRv5_rec_server.onnx')
expected='e09385400eaaaef34ceff54aeb7c4f0f1fe014c27fa8b9905d4709b65746562a'
if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
    url='https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_server.onnx'
    with requests.get(url,stream=True,timeout=(30,120)) as response:
        response.raise_for_status()
        with p.with_suffix('.part').open('wb') as f:
            for chunk in response.iter_content(1024*1024): f.write(chunk)
    p.with_suffix('.part').replace(p)
assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
print('MODEL VERIFIED',p.stat().st_size,flush=True)
PY
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY
"$job/env/bin/python" -u "$job/secondary_filter.py" --input /root/Workspace/jdj/ocr_duguang/full/review_queue.csv --model "$job/assets/ch_PP-OCRv5_rec_server.onnx" --output "$job/full"
