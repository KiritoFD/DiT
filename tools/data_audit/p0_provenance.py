#!/usr/bin/env python3
"""P0: Recover full provenance chain for all 124,486 flux-full rows on 3090.

Read-only on existing assets; writes master.csv and p0_summary.json under data_audit/.
"""
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

DIT_ROOT = Path("/root/Workspace/DiT")
AUDIT_ROOT = DIT_ROOT / "data_audit"
FLUX_CSV = DIT_ROOT / "assets/flux-full/train.csv"
STD_ROOT = DIT_ROOT / "assets/top8_merged_20261127/std_bbox64"
V5_FINAL_DIR = Path("/root/Workspace/jdj/top8_clean_v5_final2_20261128")


def resolve_path(p: str) -> str:
    if not p:
        return ""
    if os.path.isabs(p):
        return p if os.path.exists(p) else ""
    cand = DIT_ROOT / p
    if cand.exists():
        return str(cand)
    return ""


def index_std_glyphs() -> dict:
    """Index available std_bbox64 files by (script_dir, char) or filename stem."""
    idx = {}
    if not STD_ROOT.exists():
        return idx
    for root, _, files in os.walk(STD_ROOT):
        script_dir = Path(root).name
        for fn in files:
            if fn.endswith(".png"):
                stem = fn[:-4]
                idx[(script_dir, stem)] = os.path.join(root, fn)
    return idx


def main():
    t0 = time.time()
    std_idx = index_std_glyphs()
    std_dirs = sorted({k[0] for k in std_idx.keys()})

    out_csv = AUDIT_ROOT / "manifests/master.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "img_id",
        "source_dataset",
        "source_work",
        "original_author",
        "dataset_group",
        "source_path",
        "source_exists",
        "processed_path",
        "processed_exists",
        "cleaned_path",
        "cleaned_exists",
        "character_literal",
        "character_canonical",
        "std_glyph_id",
        "std_exists",
        "writer",
        "writer_id",
        "script",
        "script_id",
        "slot_name",
        "csv_ink_ratio",
        "csv_components",
        "csv_tiny_components",
        "pixel_sha256",
        "source_pixel_sha256",
        "processing",
        "quality_flags",
        "repair_history",
        "quality_tier",
    ]

    stats = {
        "total_rows": 0,
        "cleaned_exists": 0,
        "source_exists": 0,
        "processed_exists": 0,
        "both_source_and_cleaned": 0,
        "either_preclean_and_cleaned": 0,
        "std_exists": 0,
        "std_dirs": std_dirs,
        "by_slot": Counter(),
        "by_dataset_group": Counter(),
        "by_source_dataset": Counter(),
        "has_source_work": 0,
        "unique_works": set(),
        "unique_chars": set(),
        "unique_cells": set(),
        "singleton_cells": 0,
        "duplicate_pixel_sha256": 0,
        "duplicate_source_pixel_sha256": 0,
    }
    cell_counts = Counter()
    pix_sha_counts = Counter()
    src_sha_counts = Counter()

    with open(FLUX_CSV, "r", encoding="utf-8-sig", newline="") as fin, open(
        out_csv, "w", encoding="utf-8", newline=""
    ) as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()

        for row in reader:
            stats["total_rows"] += 1
            img_id = row["img_id"]
            cleaned_p = row["image_path"]
            cleaned_ok = os.path.exists(cleaned_p)

            src_raw = row.get("source_image_path", "")
            src_resolved = resolve_path(src_raw)
            src_ok = bool(src_resolved)

            sel_raw = row.get("selected_source", "")
            sel_resolved = resolve_path(sel_raw)
            # Also check V5 final2 relative path if selected_source missing
            if not sel_resolved and row.get("relative_path"):
                v5_cand = V5_FINAL_DIR / row["relative_path"]
                if v5_cand.exists():
                    sel_resolved = str(v5_cand)
            sel_ok = bool(sel_resolved)

            char = row["character"]
            script = row["script"]
            script_id = row["script_id"]
            # Check std glyph
            std_path = (
                std_idx.get((script, char))
                or std_idx.get((str(script_id), char))
                or ""
            )
            std_ok = bool(std_path)

            if cleaned_ok:
                stats["cleaned_exists"] += 1
            if src_ok:
                stats["source_exists"] += 1
            if sel_ok:
                stats["processed_exists"] += 1
            if src_ok and cleaned_ok:
                stats["both_source_and_cleaned"] += 1
            if (src_ok or sel_ok) and cleaned_ok:
                stats["either_preclean_and_cleaned"] += 1
            if std_ok:
                stats["std_exists"] += 1

            slot = row["slot_name"]
            stats["by_slot"][slot] += 1
            stats["by_dataset_group"][row.get("dataset_group", "unknown")] += 1
            stats["by_source_dataset"][row.get("source", "unknown")] += 1

            work = row.get("original_works", "").strip()
            if work:
                stats["has_source_work"] += 1
                stats["unique_works"].add(work)

            stats["unique_chars"].add(char)
            cell = (row["calligrapher"], script, char)
            stats["unique_cells"].add(cell)
            cell_counts[cell] += 1

            psha = row.get("pixel_sha256", "")
            ssha = row.get("source_pixel_sha256", "")
            if psha:
                pix_sha_counts[psha] += 1
            if ssha:
                src_sha_counts[ssha] += 1

            writer.writerow(
                {
                    "img_id": img_id,
                    "source_dataset": row.get("source", ""),
                    "source_work": work,
                    "original_author": row.get("original_author", ""),
                    "dataset_group": row.get("dataset_group", ""),
                    "source_path": src_resolved or src_raw,
                    "source_exists": int(src_ok),
                    "processed_path": sel_resolved or sel_raw,
                    "processed_exists": int(sel_ok),
                    "cleaned_path": cleaned_p,
                    "cleaned_exists": int(cleaned_ok),
                    "character_literal": char,
                    "character_canonical": char,
                    "std_glyph_id": f"{script}_{char}" if std_ok else "",
                    "std_exists": int(std_ok),
                    "writer": row["calligrapher"],
                    "writer_id": row["calligrapher_id"],
                    "script": script,
                    "script_id": script_id,
                    "slot_name": slot,
                    "csv_ink_ratio": row.get("ink_ratio", ""),
                    "csv_components": row.get("components", ""),
                    "csv_tiny_components": row.get("tiny_components_lt50", ""),
                    "pixel_sha256": psha,
                    "source_pixel_sha256": ssha,
                    "processing": row.get("processing", ""),
                    "quality_flags": "",
                    "repair_history": "",
                    "quality_tier": "unassigned",
                }
            )

    stats["singleton_cells"] = sum(1 for c in cell_counts.values() if c == 1)
    stats["unique_works_count"] = len(stats["unique_works"])
    stats["unique_chars_count"] = len(stats["unique_chars"])
    stats["unique_cells_count"] = len(stats["unique_cells"])
    stats["duplicate_pixel_sha256_rows"] = sum(
        v - 1 for v in pix_sha_counts.values() if v > 1
    )
    stats["duplicate_source_pixel_sha256_rows"] = sum(
        v - 1 for v in src_sha_counts.values() if v > 1
    )
    stats["elapsed_sec"] = round(time.time() - t0, 2)

    # Convert sets/Counters for JSON
    out_json = {
        k: (dict(v) if isinstance(v, Counter) else v)
        for k, v in stats.items()
        if not isinstance(v, set)
    }

    summary_path = AUDIT_ROOT / "provenance/p0_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)

    print(json.dumps(out_json, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
