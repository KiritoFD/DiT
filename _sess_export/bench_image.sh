#!/usr/bin/env bash
# 图片资源下载测速：同一张生成图分别经两条隧道取回
export MSYS_NO_PATHCONV=1
D=/c/Users/xy
python - <<'PY'
import json
for n in ('CPOLAR','CLOUDFLARE'):
    txt=open(f'C:/Users/xy/sse_{n}.txt',encoding='utf-8').read()
    for line in txt.splitlines():
        if line.startswith('data: ['):
            d=json.loads(line[6:])
            print(n, d[0]['url'])
            open(f'C:/Users/xy/imgurl_{n}.txt','w').write(d[0]['url'])
            break
PY
for n in CPOLAR CLOUDFLARE; do
  u=$(cat "$D/imgurl_$n.txt")
  printf '%-12s ' "$n"
  for i in 1 2 3; do
    curl -s -o /dev/null -w '%{http_code}/%{time_total}s/%{size_download}B ' -m 30 "$u"
  done
  echo
done
