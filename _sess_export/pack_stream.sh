#!/usr/bin/env bash
# 4090 上流式打包（跟随软链接），生成 100MiB 分片。
# 用法: bash _pack_stream.sh <stage_root> <tar_rootname> <parts_dir> <prefix>
# stage_root 里的软链接由 tar -h 解引用；不另落完整 tar.gz。
set -eu
STAGE=$1; ROOTNAME=$2; PARTS=$3; PREFIX=$4
CHUNK=104857600
rm -rf "$PARTS"; mkdir -p "$PARTS"
echo "== staged (follow links):"
find -L "$STAGE" -type f | wc -l
du -shL "$STAGE" | cut -f1

tar -h -C "$STAGE" --use-compress-program=pigz -cf - . \
| split -b $CHUNK -d -a 3 - "$PARTS/$PREFIX.tar.gz.part-"

cd "$PARTS"
sha256sum "$PREFIX".tar.gz.part-* > PARTS.sha256
echo "== parts: $(ls "$PREFIX".tar.gz.part-* | wc -l)"
ls -l "$PREFIX".tar.gz.part-* | awk '{s+=$5} END{printf "== total bytes: %d (%.2f GiB)\n", s, s/1073741824}'
sha256sum -c PARTS.sha256 --quiet && echo "== per-part sha OK"
