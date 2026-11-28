#!/usr/bin/env bash
set -u
cd /root/Workspace/xy
echo "[$(date +%T)] pack mccd_orig (13G zip, no recompress)"
mkdir -p _stage_mccd_orig
ln -sf /root/Workspace/xy/dataset.zip.archive _stage_mccd_orig/dataset.zip.archive
cp /root/Workspace/xy/UNIFIED_RAW/unify_and_clean_raw_dataset.py _stage_mccd_orig/ 2>/dev/null || true
bash _pack_stream.sh /root/Workspace/xy/_stage_mccd_orig mccd /root/Workspace/xy/_parts_mccd_orig mccd_orig
echo "[$(date +%T)] pack hcsu_orig (zips + extracted + scripts/passwords)"
mkdir -p _stage_hcsu_orig/HCSU
for f in bei.zip tie.zip wild.zip _extract_wild.sh _extract_tie_bei.sh wild_listing.txt tried_passwords.txt; do cp -a /root/Workspace/xy/HCSU/$f _stage_hcsu_orig/HCSU/ 2>/dev/null || true; done
for d in bei_extract tie_extract wild_extract bei tie; do
  [ -d /root/Workspace/xy/HCSU/$d ] && cp -a /root/Workspace/xy/HCSU/$d _stage_hcsu_orig/HCSU/ 2>/dev/null || true
done
bash _pack_stream.sh /root/Workspace/xy/_stage_hcsu_orig hcsu /root/Workspace/xy/_parts_hcsu_orig hcsu_orig
echo "[$(date +%T)] ALL PACKED"
