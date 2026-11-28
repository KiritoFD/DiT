#!/usr/bin/env bash
# 同口径测两个公网入口：首次冷连 + 3 次热连
export MSYS_NO_PATHCONV=1
CF=$(cat /m/DiT/rescue_4090_20261105/_upload/cloudflared_url.txt)
CP=https://323cb187.r6.cpolar.top
for name in CPOLAR CLOUDFLARE; do
  [ "$name" = CPOLAR ] && u=$CP || u=$CF
  echo "=== $name  $u"
  for path in / /config /gradio_api/info; do
    printf '  %-18s ' "$path"
    for i in 1 2 3; do
      curl -s -o /dev/null -w '%{http_code}/%{time_total}s ' -m 25 "$u$path"
    done
    echo
  done
done
