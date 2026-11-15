#!/usr/bin/env bash
# cpolar 独立转发守护 —— 与推理服务完全解耦
#
# 推理服务随便重启/改配置/换 ckpt，只要还监听 PORT，公网地址就不变；
# 本脚本只在 cpolar 自己断线退出时自动重连（免费版重连后随机域名会变，
# 最新地址写入 logs/tunnel_url.txt，也会打印到 logs/cpolar.log）。
#
#   ./cpolar_tunnel.sh [port] [bundle_dir]
set -uo pipefail

PORT="${1:-7860}"
BUNDLE="${2:-/root/Workspace/xy/DiT/bundlecheck/dist/inference_s5}"
CPOLAR="${CPOLAR:-/usr/local/bin/cpolar}"
LOG_DIR="$BUNDLE/logs"
LOG="$LOG_DIR/cpolar.log"
URLF="$LOG_DIR/tunnel_url.txt"
mkdir -p "$LOG_DIR"

[ -x "$CPOLAR" ] || { echo "cpolar 不存在: $CPOLAR" >&2; exit 1; }
[ -f /root/.cpolar/cpolar.yml ] && grep -q '^authtoken: *[^ ]' /root/.cpolar/cpolar.yml \
  || { echo "cpolar 未配置 authtoken" >&2; exit 1; }

stamp(){ date '+%F %T'; }
while true; do
  echo "[$(stamp)] start cpolar http $PORT" >> "$LOG"
  "$CPOLAR" http "$PORT" -log=stdout -log-level=INFO 2>&1 | tee -a "$LOG" \
  | while IFS= read -r line; do
      url=$(printf '%s' "$line" \
            | grep -oE 'Tunnel established at https://[^"[:space:]]+' \
            | sed 's/.*at //')
      if [ -n "$url" ]; then
        printf '%s\n' "$url" > "$URLF"
        echo "[$(stamp)] URL $url" >> "$LOG"
      fi
    done
  echo "[$(stamp)] cpolar exited, restart in 3s" >> "$LOG"
  sleep 3
done
