#!/usr/bin/env bash
# 本机「顺畅通道」守护：SSH 本地转发(4090:7860 -> 127.0.0.1:7860) + cloudflared quick tunnel
#
# 与 4090 上的 cpolar 完全独立：cpolar 保持原样不动，这里只是另一条入口。
# 两段分别看护，任一断了各自重连；cloudflared 重连后 URL 写入 cloudflared_url.txt。
#
#   bash /m/DiT/scripts/ops/tunnel_local.sh
set -uo pipefail
export MSYS_NO_PATHCONV=1

CF="/c/Program Files (x86)/cloudflared/cloudflared.exe"
OUT=/m/DiT/rescue_4090_20261105/_upload
LOG=$OUT/cloudflared_local.log
URLF=$OUT/cloudflared_url.txt
PORT=${PORT:-7860}
mkdir -p "$OUT"

stamp(){ date '+%F %T'; }
log(){ echo "[$(stamp)] $*" >> "$LOG"; }

health(){ curl -s -o /dev/null -m 8 -w '%{http_code}' "http://127.0.0.1:$PORT/" 2>/dev/null; }

# ---- SSH 转发看护（后台）----
(
  while true; do
    if [ "$(health)" != 200 ]; then
      log "ssh-forward down, restart"
      pkill -f 'ssh -o StrictHostKeyChecking=no -o ExitOnForwardFailure=yes' 2>/dev/null
      ssh -o StrictHostKeyChecking=no -o ExitOnForwardFailure=yes \
          -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
          -N -L "$PORT:127.0.0.1:$PORT" 4090 >/dev/null 2>&1 &
      sleep 4
    fi
    sleep 10
  done
) &
SSH_WATCH=$!

# ---- cloudflared 看护（前台循环）----
while true; do
  [ "$(health)" = 200 ] || { log "local not healthy, wait"; sleep 5; continue; }
  log "start cloudflared -> 127.0.0.1:$PORT"
  : > "$URLF"
  "$CF" tunnel --url "http://127.0.0.1:$PORT" --no-autoupdate --loglevel info 2>&1 \
  | tee -a "$LOG" \
  | while IFS= read -r line; do
      url=$(printf '%s' "$line" | grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' | tail -1)
      if [ -n "$url" ]; then
        printf '%s\n' "$url" > "$URLF"
        log "URL $url"
      fi
    done
  log "cloudflared exited, restart in 3s"
  sleep 3
done

kill "$SSH_WATCH" 2>/dev/null
