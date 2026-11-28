#!/usr/bin/env bash
# 生成请求端到端测速（UTF-8 payload 用文件 + --data-binary 避免 shell 编码问题）
export MSYS_NO_PATHCONV=1
D=/m/DiT/_sess_export
CF=$(cat /m/DiT/rescue_4090_20261105/_upload/cloudflared_url.txt)
CP=https://323cb187.r6.cpolar.top
printf '{"data":["\xe7\x94\xa8","0","1",0,8,1.6,"heun",0.0]}' > "$D/gen_payload.json"
for name in CPOLAR CLOUDFLARE; do
  [ "$name" = CPOLAR ] && u=$CP || u=$CF
  echo "=== $name"
  for i in 1 2; do
    t0=$(date +%s%N)
    EID=$(curl -s -m 30 -X POST "$u/gradio_api/call/_on_generate" \
          -H 'Content-Type: application/json; charset=utf-8' \
          --data-binary @C:/Users/xy/gen_payload.json \
          | python -c 'import sys,json;print(json.load(sys.stdin).get("event_id",""))')
    [ -z "$EID" ] && { echo "  POST FAIL"; continue; }
    code=$(curl -s -m 90 -N -o "C:/Users/xy/sse_$name.txt" -w '%{http_code}' "$u/gradio_api/call/_on_generate/$EID")
    t1=$(date +%s%N)
    ev=$(grep -c "^event:" "C:/Users/xy/sse_$name.txt" 2>/dev/null)
    echo "  try$i eid=$EID sse=$code events=$ev total=$(( (t1-t0)/1000000 ))ms"
  done
done
