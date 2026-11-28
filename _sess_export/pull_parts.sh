#!/usr/bin/env bash
# 拉一批分片到 J 盘并合并+校验。用法: pull_parts.sh <remote_parts_dir> <local_dir> <prefix>
set -u
R=$1; L=$2; P=$3
mkdir -p "$L"; cd "$L"
echo "== scp $R -> $L"
scp -o LogLevel=ERROR "4090:$R/*" . 2>&1 | grep -v -i "warning" || true
sha256sum -c PARTS.sha256 --quiet || { echo "PART SHA FAIL"; exit 1; }
echo "== parts verified"
cat "$P".tar.gz.part-* > "$P.tar.gz"
echo "== assembled $(stat -c %s "$P.tar.gz") bytes"
python - "$P.tar.gz" <<'PY'
import sys,hashlib
p=sys.argv[1]; h=hashlib.sha256(); f=open(p,'rb')
for b in iter(lambda:f.read(1<<22),b''): h.update(b)
print('sha256',h.hexdigest())
PY
