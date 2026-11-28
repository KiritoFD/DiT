#!/usr/bin/env bash
# Pack the staged selection (cleaned 256x256 PNGs) into one tar.gz + 100MiB parts.
# All paths are relative to /root/Workspace/xy/UNIFIED_RAW; the manifest/extras live in OUT.
set -eu
ROOT=/root/Workspace/xy/UNIFIED_RAW
OUT=/root/Workspace/xy/_selection_8writers_20261115
STAGE=/root/Workspace/xy/_selection_stage_20261115
TAR=/root/Workspace/xy/_selection_8writers_20261115.tar.gz
PARTS=/root/Workspace/xy/_selection_8writers_parts

rm -rf "$STAGE" "$PARTS" "$TAR"
mkdir -p "$STAGE/imgs" "$STAGE/meta" "$STAGE/selection" "$PARTS"

# hardlink images (zero extra disk), preserving selection manifest alongside
while IFS= read -r rel; do
  case "$rel" in
    imgs/*) ln "$ROOT/$rel" "$STAGE/$rel" 2>/dev/null || cp "$ROOT/$rel" "$STAGE/$rel" ;;
    meta/*) cp "$ROOT/$rel" "$STAGE/$rel" ;;
    CLEANED_DATASET_REPORT.md|unify_and_clean_raw_dataset.py) cp "$ROOT/$rel" "$STAGE/$rel" ;;
  esac
done < "$OUT/filelist.txt"
cp "$OUT/manifest.csv" "$OUT/summary.json" "$STAGE/selection/"

echo "staged:"
find "$STAGE" -type f | wc -l
du -sh "$STAGE"

tar czf "$TAR" -C "$STAGE" .
ls -l "$TAR"; sha256sum "$TAR" > "$TAR.sha256"; cat "$TAR.sha256"

split -b 100M -d -a 3 "$TAR" "$PARTS/selection_8writers.tar.gz.part-"
cd "$PARTS"
sha256sum selection_8writers.tar.gz.part-* > PARTS.sha256
ls -l | awk '{s+=$5} END{print "parts="NR-1" bytes="s}'
echo "part count: $(ls selection_8writers.tar.gz.part-* | wc -l)"
