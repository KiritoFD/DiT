#!/usr/bin/env bash
# 推理服务启动器（只负责 Gradio）—— 公网转发由独立的 cpolar_tunnel.sh 守护
#
#   ./serve_inference.sh                 # 起/重启推理服务，打印日志、本地与公网地址
#   ./serve_inference.sh --check         # 只跑资产闸门（逐个 ckpt），不起服务
#   ./serve_inference.sh --smoke         # 生成一张就退出
#   ./serve_inference.sh --port 7861     # 换本地端口（默认 7860）
#
# 与隧道的解耦：推理服务重启只动 tmux 'infsrv'，cpolar 守护在 tmux 'cpolar' 里
# 持续转发同一个本地端口，所以公网地址不变。cpolar 自己断线才重连（届时域名会变，
# 新地址写入 logs/tunnel_url.txt）。
set -uo pipefail

PORT=7860
MODE=serve
BUNDLE=${BUNDLE:-/root/Workspace/xy/DiT/bundlecheck/dist/inference_s5}
PY=${PY:-/root/Workspace/xy/DiT/_venv_qwenvl/bin/python}   # torch 2.5.1 + gradio 6.31.0
SESSION=${SESSION:-infsrv}
NO_CKPT_GATE=${NO_CKPT_GATE:-0}       # =1 跳过 run.py 逐 ckpt 闸门（调试用）

while [ $# -gt 0 ]; do
  case "$1" in
    --check)  MODE=check ;;
    --smoke)  MODE=smoke ;;
    --port)   PORT="$2"; shift ;;
    --port=*) PORT="${1#*=}" ;;
    --session) SESSION="$2"; shift ;;
    --no-ckpt-gate) NO_CKPT_GATE=1 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done

LOG_DIR="$BUNDLE/logs"; LOG="$LOG_DIR/console.log"; URLF="$LOG_DIR/tunnel_url.txt"
say(){ printf '%s\n' "$*"; }

# ---- 前置检查：失败直接退出，不猜 ----
[ -d "$BUNDLE" ] || { say "bundle 不存在: $BUNDLE"; exit 1; }
[ -x "$PY" ]     || { say "python 不可用: $PY"; exit 1; }
cd "$BUNDLE" || exit 1
"$PY" -c 'import torch, gradio' 2>/dev/null || { say "$PY 缺 torch/gradio"; exit 1; }
mkdir -p "$LOG_DIR"

GATE=(); [ "$NO_CKPT_GATE" = 1 ] && GATE=(--no-ckpt-gate)

# ---- check / smoke：前台，直接看输出 ----
if [ "$MODE" != serve ]; then
  "$PY" -u run.py "$MODE" --device cuda ${GATE[@]+"${GATE[@]}"} 2>&1 | tee -a "$LOG"
  exit "${PIPESTATUS[0]}"
fi

# ---- 只清理推理服务自身；不碰 cpolar 隧道 ----
tmux kill-session -t "$SESSION" 2>/dev/null
sleep 1
if ss -lnt 2>/dev/null | grep -q ":$PORT "; then
  pkill -f "run[.]py serve.*--port $PORT" 2>/dev/null; sleep 1
fi
if ss -lnt 2>/dev/null | grep -q ":$PORT "; then
  say "端口 $PORT 仍被占用且不是本脚本的进程，请换 --port 或手工处理："; ss -lntp | grep ":$PORT "; exit 1
fi
: > "$LOG"

say "GPU 已用 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null) / $(nvidia-smi --query-gpu=memory.total --format=csv,noheader 2>/dev/null)"
tmux new-session -d -s "$SESSION" -x 200 -y 50 \
  "cd '$BUNDLE' && '$PY' -u run.py serve --device cuda --port $PORT ${GATE[*]} 2>&1 | tee '$LOG'"
say "服务已在 tmux '$SESSION' 启动（资产闸门约 30–60s），等待就绪…"

LOCAL_RE="http://(0\.0\.0\.0|127\.0\.0\.1):$PORT"
for _ in $(seq 1 150); do                                    # 最多 5 分钟
  grep -qE "$LOCAL_RE" "$LOG" 2>/dev/null && break
  tmux has-session -t "$SESSION" 2>/dev/null || break
  sleep 2
done

say "---------------------------- 服务日志 ----------------------------"
cat "$LOG"
say "-----------------------------------------------------------------"

if ! tmux has-session -t "$SESSION" 2>/dev/null; then
  say "服务进程已退出（见上方日志）。"; exit 1
fi
if ! grep -qE "$LOCAL_RE" "$LOG"; then
  say "未见就绪标志，服务仍在跑。跟踪：ssh -t 4090 'tmux attach -t $SESSION'"; exit 0
fi

PUB=''; [ -f "$URLF" ] && PUB=$(head -1 "$URLF")
say ""
say "本地地址 : ssh -N -L $PORT:127.0.0.1:$PORT 4090  然后浏览器开 http://127.0.0.1:$PORT"
if tmux has-session -t cpolar 2>/dev/null && [ -n "$PUB" ]; then
  say "公网地址 : $PUB        （由 cpolar 守护转发，服务重启不影响）"
else
  say "公网地址 : 未就绪（cpolar 会话未运行）。启动：tmux new -d -s cpolar '/root/Workspace/xy/DiT/cpolar_tunnel.sh $PORT'"
fi
say "日志     : $LOG   /   $LOG_DIR/cpolar.log"
say "会话     : tmux attach -t $SESSION   /   tmux attach -t cpolar"
