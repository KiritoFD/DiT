#!/usr/bin/env bash
# 4090 -> J 盘长传，等待式：远端每批打包完成后自动拉取、合并、逐片校验。
set -u
BASE=/j/DiT_raw_full_20261115
LOG=$BASE/pull.log
mkdir -p "$BASE"
exec >> "$LOG" 2>&1
say(){ echo "[$(date '+%F %T')] $*"; }

wait_and_pull(){ # remote_parts_dir  local_dir  prefix
  local R=$1 L=$2 P=$3
  mkdir -p "$L"
  if [ -f "$L/.done_$P" ]; then say "SKIP $P"; return 0; fi
  for i in $(seq 1 240); do
    if timeout 25 ssh -o LogLevel=ERROR 4090 "test -f $R/PARTS.sha256" 2>/dev/null; then break; fi
    [ $((i % 15)) -eq 1 ] && say "WAIT $P parts ($i)"
    sleep 20
  done
  say "SCP $P"
  scp -o LogLevel=ERROR "4090:$R/*" "$L/" 2>&1 | grep -v -i warning || true
  ( cd "$L" && sha256sum -c PARTS.sha256 --quiet ) || { say "PART SHA FAIL $P"; return 1; }
  say "PARTS OK $P"
  ( cd "$L" && cat "$P".tar.gz.part-* > "$P.tar.gz" )
  say "ASSEMBLED $P $(stat -c %s "$L/$P.tar.gz") bytes"
  touch "$L/.done_$P"
}

say "===== START ====="
wait_and_pull /root/Workspace/xy/_parts_clean_full "$BASE/clean_full" clean_full
wait_and_pull /root/Workspace/xy/_parts_mccd_orig "$BASE/mccd_orig" mccd_orig
wait_and_pull /root/Workspace/xy/_parts_hcsu_orig "$BASE/hcsu_orig" hcsu_orig
say "===== ALL DONE ====="
du -sh "$BASE"/* 2>/dev/null
