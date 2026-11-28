#!/usr/bin/env bash
# 本机 cloudflared quick tunnel -> 本地 7860（由 SSH 转发到 4090 的 Gradio）
# 与 4090 上的 cpolar 完全独立，可并行比对速度。
set -uo pipefail
export MSYS_NO_PATHCONV=1
CF="/c/Program Files (x86)/cloudflared/cloudflared.exe"
LOG=/m/DiT/rescue_4090_20261105/_upload/cloudflared_local.log
: > "$LOG"

echo "=== 先确认本地转发健康 ==="
curl -s -o /dev/null -w 'local / -> %{http_code} %{time_total}s\n' -m 10 http://127.0.0.1:7860/
curl -s -o /dev/null -w 'local /config -> %{http_code} %{time_total}s\n' -m 10 http://127.0.0.1:7860/config

echo "=== 启动 cloudflared ==="
"$CF" tunnel --url http://127.0.0.1:7860 --no-autoupdate --loglevel info 2>&1 | tee "$LOG" &
CFPID=$!
URL=''
for i in $(seq 1 45); do
  URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$LOG" | tail -1)
  [ -n "$URL" ] && break
  kill -0 "$CFPID" 2>/dev/null || break
  sleep 1
done
echo "cloudflared pid=$CFPID"
if [ -n "$URL" ]; then
  printf '%s\n' "$URL" > /m/DiT/rescue_4090_20261105/_upload/cloudflared_url.txt
  echo "URL: $URL"
  sleep 3
  curl -s -o /dev/null -w 'public / -> %{http_code} %{time_total}s\n' -m 20 "$URL/"
  curl -s -o /dev/null -w 'public /config -> %{http_code} %{time_total}s\n' -m 20 "$URL/config"
else
  echo "NO URL"; tail -20 "$LOG"
fi
wait "$CFPID"
