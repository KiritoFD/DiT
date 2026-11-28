#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/Workspace/DiT_clean_v5_20261128
exec 9>"$ROOT/setup/cleaning.lock"
flock -n 9
trap 'printf "failed\n" > "$ROOT/setup/pipeline_status.txt"' ERR
while ! test -f "$ROOT/setup/transfer_verified.json" || \
      ! grep -qx complete "$ROOT/setup/model_status.txt" 2>/dev/null || \
      ! grep -qx complete "$ROOT/setup/environment_status.txt" 2>/dev/null; do
    if grep -qx failed "$ROOT/setup/model_status.txt" 2>/dev/null; then exit 1; fi
    printf 'waiting_for_setup\n' > "$ROOT/setup/pipeline_status.txt"
    sleep 45
done
while true; do
    if test -f "$ROOT/setup/protected_gpu.pid"; then
        BLOCKER=$(cat "$ROOT/setup/protected_gpu.pid")
        if test -r "/proc/$BLOCKER/cmdline" && tr '\0' ' ' < "/proc/$BLOCKER/cmdline" | grep -q 'exp.paper_audit.run_4090_audit'; then
            printf 'waiting_for_existing_paper_audit: pid=%s\n' "$BLOCKER" > "$ROOT/setup/pipeline_status.txt"
            sleep 45
            continue
        fi
    fi
    read -r FREE UTIL < <(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr ',' ' ')
    if (( FREE >= 19000 && UTIL <= 10 )); then break; fi
    printf 'waiting_for_gpu: free_MiB=%s utilization=%s\n' "$FREE" "$UTIL" > "$ROOT/setup/pipeline_status.txt"
    sleep 45
done
printf 'running\n' > "$ROOT/setup/pipeline_status.txt"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/setup/inductor_cache"
export TRITON_CACHE_DIR="$ROOT/setup/triton_cache"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
if test -f "$ROOT/setup/performance/selected.json"; then
    "$ROOT/venv/bin/python" -u "$ROOT/tools/worker.py" --root "$ROOT" --config "$ROOT/setup/performance/selected.json"
else
    "$ROOT/venv/bin/python" -u "$ROOT/tools/worker.py" --root "$ROOT" --batch 8 --vae-slicing
fi
if test -f "$ROOT/output/DONE.json"; then printf 'complete\n'; else printf 'stopped\n'; fi > "$ROOT/setup/pipeline_status.txt"
