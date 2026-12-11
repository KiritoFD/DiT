"""Read-only 4-level CPU image & label audit across all 124,486 full-clean training rows."""
import argparse
import csv
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_STATE = {}


def _load_opencc_char_maps(dict_dir: Path):
    t2s = {}
    s2t = {}
    ts_path = dict_dir / "TSCharacters.txt"
    st_path = dict_dir / "STCharacters.txt"
    if ts_path.is_file():
        for line in ts_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split("\t")
            if len(parts) >= 2 and len(parts[0]) == 1:
                alts = [c for c in parts[1].split(" ") if len(c) == 1]
                if alts:
                    t2s[parts[0]] = alts[0]
    if st_path.is_file():
        for line in st_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split("\t")
            if len(parts) >= 2 and len(parts[0]) == 1:
                alts = [c for c in parts[1].split(" ") if len(c) == 1 and c != parts[0]]
                if alts:
                    s2t[parts[0]] = alts
    return t2s, s2t


def _load_std_masks(std_root: Path):
    index_path = std_root / "index.csv"
    if not index_path.is_file():
        raise FileNotFoundError(f"STD index.csv not found: {index_path}")
    masks = {}
    with index_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["script_id"]), row["character"])
            p = std_root / row["path"]
            with Image.open(p) as im:
                arr64 = np.asarray(im.convert("L"), dtype=np.uint8)
            arr256 = cv2.resize(arr64, (256, 256), interpolation=cv2.INTER_LINEAR)
            masks[key] = arr256 >= 128
    return masks


def _count_holes_b1(fg_mask: np.ndarray, min_hole_area: int = 4) -> int:
    """Count enclosed background holes (area >= min_hole_area) via 1px padded complement."""
    padded = np.pad(fg_mask.astype(np.uint8), ((1, 1), (1, 1)), mode="constant", constant_values=0)
    bg = (1 - padded).astype(np.uint8)
    num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)
    # label 0 is fg, label 1 (touching (0,0)) is exterior background
    holes = 0
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_LEFT] == 0 and stats[lbl, cv2.CC_STAT_TOP] == 0:
            continue
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= min_hole_area:
            holes += 1
    return holes


def _mask_spatial_vars(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(ys) < 4:
        return 0.0, 0.0
    return float(np.var(ys)), float(np.var(xs))


def _init_worker(root_str: str, std_masks: dict, t2s: dict, s2t: dict):
    _STATE["root"] = Path(root_str)
    _STATE["std_masks"] = std_masks
    _STATE["t2s"] = t2s
    _STATE["s2t"] = s2t
    _STATE["dilate_k"] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))


def _read_gray_256(path: Path):
    if not path.is_file():
        return None
    with Image.open(path) as im:
        if im.size != (256, 256):
            im = im.resize((256, 256), Image.Resampling.BICUBIC)
        return np.asarray(im.convert("L"), dtype=np.float32) / 255.0


def _audit_row(row: dict) -> dict:
    root: Path = _STATE["root"]
    std_masks: dict = _STATE["std_masks"]
    t2s: dict = _STATE["t2s"]
    s2t: dict = _STATE["s2t"]
    dilate_k = _STATE["dilate_k"]

    img_id = int(row["img_id"])
    writer = row["calligrapher"]
    script = row["script"]
    char = row["character"]
    sid = int(row["script_id"])
    group = row["dataset_group"]

    tgt_path = Path(row["image_path"])
    if not tgt_path.is_absolute():
        tgt_path = root / tgt_path
    src_path = Path(row["source_image_path"])
    if not src_path.is_absolute():
        src_path = root / src_path

    tgt_gray = _read_gray_256(tgt_path)
    if tgt_gray is None:
        return dict(img_id=img_id, calligrapher=writer, script=script, character=char,
                    dataset_group=group, target_exists=False)

    # 1. Target polarity (8px outer frame) & ink
    edge = np.zeros((256, 256), dtype=bool)
    edge[:8, :] = True
    edge[-8:, :] = True
    edge[:, :8] = True
    edge[:, -8:] = True
    border_vals = tgt_gray[edge]
    target_border_median = float(np.median(border_vals))
    target_border_dark_frac = float((border_vals < 0.5).mean())
    flag_unflipped_polarity = (target_border_median < 0.5) or (target_border_dark_frac > 0.5)

    tgt_mask = tgt_gray < 0.5
    target_ink_ratio = float(tgt_mask.mean())
    target_soft_ink = float((1.0 - tgt_gray).mean())
    flag_blank = target_ink_ratio < 0.003

    # 2. Target components, EDT max radius, holes, isolated speckles
    tgt_u8 = tgt_mask.astype(np.uint8)
    edt = cv2.distanceTransform(tgt_u8, cv2.DIST_L2, 5)
    edt_max_radius = float(edt.max()) if tgt_u8.any() else 0.0
    target_holes_b1 = _count_holes_b1(tgt_mask, min_hole_area=4) if not flag_unflipped_polarity else -1

    num_comp, labels, stats, _ = cv2.connectedComponentsWithStats(tgt_u8, connectivity=8)
    tgt_comp_ge12 = 0
    main_mask = np.zeros((256, 256), dtype=np.uint8)
    small_ids = []
    for lbl in range(1, num_comp):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= 12:
            tgt_comp_ge12 += 1
        if area >= 50:
            main_mask[labels == lbl] = 1
        elif area < 25:
            small_ids.append(lbl)

    isolated_speckle_count = 0
    if small_ids and main_mask.any():
        dist_to_main = cv2.distanceTransform(1 - main_mask, cv2.DIST_L2, 5)
        for lbl in small_ids:
            if float(dist_to_main[labels == lbl].min()) > 14.0:
                isolated_speckle_count += 1
    flag_speckle_review = isolated_speckle_count > 0

    # 3. STD lookup, hole collapse, and quadrant deficit (for non-cursive)
    std_mask = std_masks.get((sid, char))
    if std_mask is None:
        std_mask = std_masks.get((0, char))
    std_available = std_mask is not None
    std_holes_b1 = -1
    hole_collapse_delta = 0
    max_quad_deficit_std = 0.0
    min_quad_tgt_frac = 1.0
    flag_missing_radical = False

    if std_available:
        std_holes_b1 = _count_holes_b1(std_mask, min_hole_area=4)
        if target_holes_b1 >= 0:
            hole_collapse_delta = std_holes_b1 - target_holes_b1
        if script != "草" and std_mask.any() and tgt_mask.any() and not flag_unflipped_polarity:
            sy, sx = np.nonzero(std_mask)
            cy_std = float(sy.mean())
            cx_std = float(sx.mean())
            yy, xx = np.ogrid[:256, :256]
            halves = (
                xx < cx_std,
                xx >= cx_std,
                yy < cy_std,
                yy >= cy_std,
            )
            std_sum = float(std_mask.sum())
            tgt_sum = float(tgt_mask.sum())
            for hmask in halves:
                sf_q = float((std_mask & hmask).sum()) / std_sum
                tf_q = float((tgt_mask & hmask).sum()) / tgt_sum
                if sf_q > 0.20:
                    deficit = sf_q - tf_q
                    if deficit > max_quad_deficit_std:
                        max_quad_deficit_std = deficit
                    if tf_q < min_quad_tgt_frac:
                        min_quad_tgt_frac = tf_q
                    if tf_q < 0.03:
                        flag_missing_radical = True

    flag_ink_blob_collapse = bool(
        (not flag_unflipped_polarity)
        and (target_ink_ratio > 0.40)
        and (edt_max_radius > 20.0)
        and std_available
        and (hole_collapse_delta >= 2)
    )

    # 4. Source vs Target comparison (hallucination & shattering)
    src_gray = _read_gray_256(src_path)
    src_exists = src_gray is not None
    src_unflipped = False
    source_ink_ratio = -1.0
    target_to_source_ink_ratio = -1.0
    halluc_overflow_ratio = -1.0
    spatial_var_ratio_y = -1.0
    spatial_var_ratio_x = -1.0
    src_comp_ge12 = -1
    delta_comp_break = 0
    flag_hallucination_candidate = False
    flag_shattering = False

    if src_exists:
        src_edge = src_gray[edge]
        src_unflipped = (float(np.median(src_edge)) < 0.5) or (float((src_edge < 0.5).mean()) > 0.5)
        src_mask = src_gray < 0.5
        source_ink_ratio = float(src_mask.mean())
        target_to_source_ink_ratio = target_ink_ratio / max(source_ink_ratio, 1e-4)

        if (not src_unflipped) and (not flag_unflipped_polarity):
            env10 = cv2.dilate(src_mask.astype(np.uint8), dilate_k) > 0
            tgt_sum_i = int(tgt_mask.sum())
            halluc_overflow_ratio = float((tgt_mask & (~env10)).sum() / max(tgt_sum_i, 1))

            vy_s, vx_s = _mask_spatial_vars(src_mask)
            vy_t, vx_t = _mask_spatial_vars(tgt_mask)
            spatial_var_ratio_y = vy_t / (vy_s + 16.0)
            spatial_var_ratio_x = vx_t / (vx_s + 16.0)

            num_sc, _, sstats, _ = cv2.connectedComponentsWithStats(src_mask.astype(np.uint8), connectivity=8)
            src_comp_ge12 = sum(1 for lbl in range(1, num_sc) if int(sstats[lbl, cv2.CC_STAT_AREA]) >= 12)
            delta_comp_break = tgt_comp_ge12 - src_comp_ge12

            flag_hallucination_candidate = bool(
                (source_ink_ratio < 0.035)
                or (target_to_source_ink_ratio > 2.2)
                or (halluc_overflow_ratio > 0.18)
                or (spatial_var_ratio_y > 3.0)
                or (spatial_var_ratio_x > 3.0)
            )
            flag_shattering = bool((delta_comp_break >= 3) and (target_to_source_ink_ratio < 0.80))

    # 5. OpenCC Trad/Simp STD candidate annotation (never mutating character)
    t2s_c = t2s.get(char, char)
    trad_alts = s2t.get(char, [])
    trad_in_std = [c for c in trad_alts if (sid, c) in std_masks or (0, c) in std_masks]
    flag_simp_trad_candidate = len(trad_in_std) > 0

    return dict(
        img_id=img_id,
        calligrapher=writer,
        script=script,
        character=char,
        dataset_group=group,
        target_exists=True,
        src_exists=src_exists,
        src_unflipped=src_unflipped,
        std_available=std_available,
        target_border_median=round(target_border_median, 4),
        target_border_dark_frac=round(target_border_dark_frac, 4),
        target_ink_ratio=round(target_ink_ratio, 5),
        target_soft_ink=round(target_soft_ink, 5),
        source_ink_ratio=round(source_ink_ratio, 5),
        target_to_source_ink_ratio=round(target_to_source_ink_ratio, 4),
        halluc_overflow_ratio=round(halluc_overflow_ratio, 4),
        spatial_var_ratio_y=round(spatial_var_ratio_y, 3),
        spatial_var_ratio_x=round(spatial_var_ratio_x, 3),
        tgt_comp_ge12=tgt_comp_ge12,
        src_comp_ge12=src_comp_ge12,
        delta_comp_break=delta_comp_break,
        edt_max_radius=round(edt_max_radius, 2),
        target_holes_b1=target_holes_b1,
        std_holes_b1=std_holes_b1,
        hole_collapse_delta=hole_collapse_delta,
        max_quad_deficit_std=round(max_quad_deficit_std, 4),
        min_quad_tgt_frac=round(min_quad_tgt_frac, 4),
        isolated_speckle_count=isolated_speckle_count,
        t2s_char=t2s_c,
        trad_std_candidates="".join(trad_in_std),
        flag_blank=flag_blank,
        flag_unflipped_polarity=flag_unflipped_polarity,
        flag_ink_blob_collapse=flag_ink_blob_collapse,
        flag_hallucination_candidate=flag_hallucination_candidate,
        flag_shattering=flag_shattering,
        flag_missing_radical=flag_missing_radical,
        flag_speckle_review=flag_speckle_review,
        flag_simp_trad_candidate=flag_simp_trad_candidate,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/Workspace/DiT"))
    parser.add_argument("--train-csv", type=Path,
                        default=Path("/root/Workspace/DiT/assets/flux-full/train_weighted_50k.csv"))
    parser.add_argument("--std-root", type=Path,
                        default=Path("/root/Workspace/DiT/assets/top8_merged_v4_20261127/std_bbox64"))
    parser.add_argument("--opencc-dict-dir", type=Path,
                        default=Path("/root/Workspace/DiT/assets/remote96_eval_20261121/ocr_assets/legacy_rapidocr_v4/opencc/dictionary"))
    parser.add_argument("--out-csv", type=Path,
                        default=Path("/root/Workspace/DiT/assets/flux-full/posttrain_1203/audit_v2.csv"))
    parser.add_argument("--out-summary", type=Path,
                        default=Path("/root/Workspace/DiT/assets/flux-full/posttrain_1203/audit_v2_summary.json"))
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    t0 = time.monotonic()
    root = args.root.resolve(strict=True)
    with args.train_csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    std_masks = _load_std_masks(args.std_root)
    t2s, s2t = _load_opencc_char_maps(args.opencc_dict_dir)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "img_id", "calligrapher", "script", "character", "dataset_group",
        "target_exists", "src_exists", "src_unflipped", "std_available",
        "target_border_median", "target_border_dark_frac",
        "target_ink_ratio", "target_soft_ink", "source_ink_ratio",
        "target_to_source_ink_ratio", "halluc_overflow_ratio",
        "spatial_var_ratio_y", "spatial_var_ratio_x",
        "tgt_comp_ge12", "src_comp_ge12", "delta_comp_break",
        "edt_max_radius", "target_holes_b1", "std_holes_b1", "hole_collapse_delta",
        "max_quad_deficit_std", "min_quad_tgt_frac", "isolated_speckle_count",
        "t2s_char", "trad_std_candidates",
        "flag_blank", "flag_unflipped_polarity", "flag_ink_blob_collapse",
        "flag_hallucination_candidate", "flag_shattering",
        "flag_missing_radical", "flag_speckle_review", "flag_simp_trad_candidate",
    ]

    flag_keys = [k for k in fieldnames if k.startswith("flag_")]
    totals = Counter()
    by_group = defaultdict(Counter)
    by_slot = defaultdict(Counter)
    examples = defaultdict(list)

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(root), std_masks, t2s, s2t),
    ) as pool:
        tmp_csv = args.out_csv.with_suffix(".csv.tmp")
        with tmp_csv.open("w", encoding="utf-8", newline="") as out_f:
            writer_csv = csv.DictWriter(out_f, fieldnames=fieldnames)
            writer_csv.writeheader()
            for idx, rec in enumerate(pool.map(_audit_row, rows, chunksize=256)):
                writer_csv.writerow({k: rec.get(k, "") for k in fieldnames})
                grp = rec["dataset_group"]
                slot = f"{rec['calligrapher']}/{rec['script']}"
                totals["rows"] += 1
                by_group[grp]["rows"] += 1
                by_slot[slot]["rows"] += 1
                for col in ("target_exists", "src_exists", "src_unflipped", "std_available"):
                    if rec.get(col):
                        totals[col] += 1
                        by_group[grp][col] += 1
                for fk in flag_keys:
                    if rec.get(fk):
                        totals[fk] += 1
                        by_group[grp][fk] += 1
                        by_slot[slot][fk] += 1
                        if len(examples[fk]) < 15:
                            examples[fk].append(dict(
                                img_id=rec["img_id"], slot=slot, char=rec["character"],
                                group=grp, tgt_ink=rec.get("target_ink_ratio"),
                                src_ink=rec.get("source_ink_ratio"),
                                overflow=rec.get("halluc_overflow_ratio"),
                                var_y=rec.get("spatial_var_ratio_y"),
                                d_comp=rec.get("delta_comp_break"),
                                holes_delta=rec.get("hole_collapse_delta"),
                                edt_r=rec.get("edt_max_radius"),
                                min_q=rec.get("min_quad_tgt_frac"),
                                trad=rec.get("trad_std_candidates"),
                            ))
                if (idx + 1) % 25000 == 0:
                    print(f"audited {idx + 1}/{len(rows)} in {time.monotonic() - t0:.1f}s", flush=True)
        os.replace(tmp_csv, args.out_csv)

    summary = dict(
        observed_at=datetime.now(timezone.utc).isoformat(),
        read_only=True,
        elapsed_seconds=round(time.monotonic() - t0, 2),
        total_rows=totals["rows"],
        std_masks_loaded=len(std_masks),
        opencc_t2s_entries=len(t2s),
        opencc_s2t_entries=len(s2t),
        totals=dict(totals),
        by_group={k: dict(v) for k, v in sorted(by_group.items())},
        by_slot={k: dict(v) for k, v in sorted(by_slot.items())},
        examples=dict(examples),
        out_csv=str(args.out_csv),
    )
    tmp_sum = args.out_summary.with_suffix(".json.tmp")
    tmp_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_sum, args.out_summary)
    print(json.dumps(dict(
        state="completed_audit_v2",
        total_rows=summary["total_rows"],
        elapsed_seconds=summary["elapsed_seconds"],
        totals=summary["totals"],
    ), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
