#!/usr/bin/env python3
"""P0: Recover 100% full provenance chain for all 124,486 flux-full rows on 3090."""
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

DIT_ROOT = Path("/root/Workspace/DiT")
AUDIT_ROOT = DIT_ROOT / "data_audit"
FLUX_CSV = DIT_ROOT / "assets/flux-full/train.csv"
JDJ_CSV = Path("/root/Workspace/jdj/top8_images_20261127/images.csv")
EVAL_CSV = DIT_ROOT / "assets/remote96_eval_20261121/eval/eval_test200.csv"
STD_ROOT = DIT_ROOT / "assets/top8_merged_20261127/std_bbox64"
V5_FINAL_DIR = Path("/root/Workspace/jdj/top8_clean_v5_final2_20261128")
FLUX_RAW_DIR = DIT_ROOT / "data/selection_8writers/imgs"
FLUX_BIN_DIR = DIT_ROOT / "assets/new8_20261115/data_binary/data/selection_8writers/imgs"
ZITIE_PNG_PREFIX = "/root/Workspace/jdj/zitie_png/"
ZITIE_JPG_PREFIX = "/root/Workspace/jdj/zitie_jpg/zitie/"


def resolve_path(p: str) -> str:
    if not p:
        return ""
    if os.path.isabs(p):
        return p if os.path.exists(p) else ""
    cand = DIT_ROOT / p
    return str(cand) if cand.exists() else ""


def load_jdj_map() -> dict:
    with open(JDJ_CSV, "r", encoding="utf-8-sig", newline="") as f:
        return {row["relative_path"]: row for row in csv.DictReader(f)}


def load_eval_ids() -> set:
    with open(EVAL_CSV, "r", encoding="utf-8-sig", newline="") as f:
        return {row["img_id"] for row in csv.DictReader(f)}


FIELDNAMES = [
    "img_id", "source_dataset", "dataset_group", "source_work", "work_hash",
    "original_author", "raw_scan_path", "raw_scan_exists", "binary_source_path",
    "binary_source_exists", "processed_path", "processed_exists", "cleaned_path",
    "cleaned_exists", "character_literal", "character_canonical", "jdj_chars_json",
    "jdj_multi_char", "std_glyph_id", "std_glyph_path", "std_exists", "writer",
    "writer_id", "script", "script_id", "slot_name", "csv_ink_ratio",
    "csv_components", "csv_tiny_components", "pixel_sha256", "source_pixel_sha256",
    "processing", "eval200_id_overlap", "source_group_id", "quality_flags",
    "repair_history", "quality_tier",
]


def main():
    t0 = time.time()
    jdj_map = load_jdj_map()
    eval_ids = load_eval_ids()
    out_csv = AUDIT_ROOT / "manifests/master.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    stats = {
        "total_rows": 0, "raw_scan_exists": 0, "binary_source_exists": 0,
        "processed_exists": 0, "cleaned_exists": 0, "full_chain_exists": 0,
        "std_exists": 0, "eval200_id_overlap": 0, "jdj_char_mismatch": 0,
        "jdj_multi_char_rows": 0, "has_source_work": 0,
        "by_slot": Counter(), "by_dataset_group": Counter(),
        "by_source_dataset": Counter(), "by_processing": Counter(),
        "unique_works": set(), "unique_work_hashes": set(),
        "unique_chars": set(), "unique_cells": set(),
    }
    cell_counts, pix_sha, src_sha, raw_cnt = Counter(), Counter(), Counter(), Counter()
    slot_cells, slot_chars = {}, {}

    with open(FLUX_CSV, "r", encoding="utf-8-sig", newline="") as fin, open(
        out_csv, "w", encoding="utf-8", newline=""
    ) as fout:
        writer = csv.DictWriter(fout, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in csv.DictReader(fin):
            stats["total_rows"] += 1
            img_id, dgroup, src_ds = row["img_id"], row["dataset_group"], row["source"]
            cleaned_p = row["image_path"]
            cleaned_ok = os.path.exists(cleaned_p)
            sel = resolve_path(row["selected_source"]) or resolve_path(row["source_image_path"])
            if not sel and row["relative_path"]:
                v5 = V5_FINAL_DIR / row["relative_path"]
                if v5.exists():
                    sel = str(v5)
            proc_ok = bool(sel)

            work = row["original_works"]
            jdj_chars_json, jdj_multi = "", 0
            if dgroup == "new":
                sp = row["source_image_path"]
                jrow = jdj_map[sp[sp.index("images/"):]]
                bin_p = jrow["source_path"]
                assert bin_p.startswith(ZITIE_PNG_PREFIX), bin_p
                zrel = bin_p[len(ZITIE_PNG_PREFIX):]
                raw_p = ZITIE_JPG_PREFIX + os.path.splitext(zrel)[0] + ".jpg"
                work_hash = os.path.dirname(zrel)
                work = work or jrow["works"]
                jdj_chars_json = jrow["char"]
                jchars = json.loads(jdj_chars_json)
                if row["character"] not in jchars:
                    stats["jdj_char_mismatch"] += 1
                if len(jchars) > 1:
                    jdj_multi = 1
                    stats["jdj_multi_char_rows"] += 1
            elif dgroup == "flux":
                raw_p = str(FLUX_RAW_DIR / f"{img_id}.png")
                bin_p = str(FLUX_BIN_DIR / f"{img_id}.png")
                work_hash = f"flux:{src_ds}:{work or 'unknown'}"
            else:
                raise ValueError(f"Unknown dataset_group: {dgroup}")


            raw_ok = os.path.exists(raw_p)
            bin_ok = os.path.exists(bin_p)
            ch = row["character"]
            script, script_id = row["script"], row["script_id"]
            std_id = f"{script_id}/U+{ord(ch):05X}"
            std_p = str(STD_ROOT / str(script_id) / f"U+{ord(ch):05X}.png")
            std_ok = os.path.exists(std_p)
            eval_ov = int(img_id in eval_ids)

            stats["raw_scan_exists"] += int(raw_ok)
            stats["binary_source_exists"] += int(bin_ok)
            stats["processed_exists"] += int(proc_ok)
            stats["cleaned_exists"] += int(cleaned_ok)
            stats["full_chain_exists"] += int(raw_ok and bin_ok and proc_ok and cleaned_ok and std_ok)
            stats["std_exists"] += int(std_ok)
            stats["eval200_id_overlap"] += eval_ov

            slot = row["slot_name"]
            stats["by_slot"][slot] += 1
            stats["by_dataset_group"][dgroup] += 1
            stats["by_source_dataset"][src_ds] += 1
            stats["by_processing"][row["processing"]] += 1
            if work:
                stats["has_source_work"] += 1
                stats["unique_works"].add(work)
            stats["unique_work_hashes"].add(work_hash)
            stats["unique_chars"].add(ch)
            cell = (row["calligrapher"], script, ch)
            stats["unique_cells"].add(cell)
            cell_counts[cell] += 1
            slot_cells.setdefault(slot, set()).add(cell)
            slot_chars.setdefault(slot, set()).add(ch)

            psha, ssha = row["pixel_sha256"], row["source_pixel_sha256"]
            if psha:
                pix_sha[psha] += 1
            if ssha:
                src_sha[ssha] += 1
            raw_cnt[raw_p] += 1

            writer.writerow({
                "img_id": img_id, "source_dataset": src_ds, "dataset_group": dgroup,
                "source_work": work, "work_hash": work_hash,
                "original_author": row["original_author"],
                "raw_scan_path": raw_p, "raw_scan_exists": int(raw_ok),
                "binary_source_path": bin_p, "binary_source_exists": int(bin_ok),
                "processed_path": sel, "processed_exists": int(proc_ok),
                "cleaned_path": cleaned_p, "cleaned_exists": int(cleaned_ok),
                "character_literal": ch, "character_canonical": ch,
                "jdj_chars_json": jdj_chars_json, "jdj_multi_char": jdj_multi,
                "std_glyph_id": std_id, "std_glyph_path": std_p, "std_exists": int(std_ok),
                "writer": row["calligrapher"], "writer_id": row["calligrapher_id"],
                "script": script, "script_id": script_id, "slot_name": slot,
                "csv_ink_ratio": row["ink_ratio"], "csv_components": row["components"],
                "csv_tiny_components": row["tiny_components_lt50"],
                "pixel_sha256": psha, "source_pixel_sha256": ssha,
                "processing": row["processing"], "eval200_id_overlap": eval_ov,
                "source_group_id": f"{work_hash}|{ch}",
                "quality_flags": "", "repair_history": "", "quality_tier": "unassigned",
            })

    out_json = {
        k: (dict(v) if isinstance(v, Counter) else v)
        for k, v in stats.items()
        if not isinstance(v, set)
    }
    out_json.update({
        "singleton_cells": sum(1 for c in cell_counts.values() if c == 1),
        "unique_works_count": len(stats["unique_works"]),
        "unique_work_hashes_count": len(stats["unique_work_hashes"]),
        "unique_chars_count": len(stats["unique_chars"]),
        "unique_cells_count": len(stats["unique_cells"]),
        "duplicate_pixel_sha256_rows": sum(v - 1 for v in pix_sha.values() if v > 1),
        "duplicate_source_pixel_sha256_rows": sum(v - 1 for v in src_sha.values() if v > 1),
        "duplicate_raw_scan_path_rows": sum(v - 1 for v in raw_cnt.values() if v > 1),
        "per_slot_summary": {
            s: {
                "rows": stats["by_slot"][s],
                "unique_chars": len(slot_chars[s]),
                "unique_cells": len(slot_cells[s]),
            }
            for s in sorted(stats["by_slot"])
        },
        "elapsed_sec": round(time.time() - t0, 2),
    })

    summary_path = AUDIT_ROOT / "provenance/p0_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)
    print(json.dumps(out_json, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
