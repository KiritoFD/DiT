"""Stage G3a: Fuse P1/P5 + G1a(Emb) + G2a(LPIPS) + G2b(S4 FM) to select Qwen3-VL-8B audit cohort."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--audit-root", type=Path, default=Path("/root/Workspace/DiT/data_audit"))
    p.add_argument("--out-dir", type=Path, default=Path("/root/Workspace/DiT/data_audit/deep_clean_v2"))
    p.add_argument("--clean-sample-per-slot", type=int, default=250)
    p.add_argument("--seed", type=int, default=20261205)
    return p.parse_args()


def z_by_group(vals: np.ndarray, keys) -> np.ndarray:
    z = np.zeros(len(vals), dtype=np.float32)
    arr_k = np.asarray(keys)
    for k in sorted(set(arr_k)):
        m = arr_k == k
        v = vals[m].astype(np.float64)
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med))) * 1.4826 + 1e-6
        z[m] = ((v - med) / mad).astype(np.float32)
    return z


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with (args.audit_root / "manifests/master.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    slots = np.array([r["slot_name"] for r in rows])
    actions = np.array([r["repair_history"] for r in rows])

    p1 = np.load(args.audit_root / "quality_statistics/p1_features.npz", allow_pickle=True)
    p5 = np.load(args.audit_root / "quality_statistics/p5_final_features.npz", allow_pickle=True)
    g1a = np.load(args.out_dir / "g1a_duguang_audit.npz", allow_pickle=True)
    g2a = np.load(args.out_dir / "g2a_lpips_audit.npz", allow_pickle=True)
    g2b = np.load(args.out_dir / "g2b_s4_audit.npz", allow_pickle=True)

    mnames = list(p1["metric_names"])
    f1, f5 = p1["features"], p5["features"]
    col1 = lambda name: f1[:, mnames.index(name)]
    col5 = lambda name: f5[:, mnames.index(name)]

    # Stratify LPIPS by (slot, raw_dark_bg) so rubbings vs white-paper scans are fairly compared
    rk_keys = [f"{sl}|{int(db)}" for sl, db in zip(slots, g2a["raw_dark_bg"])]
    lpips_rk_z = z_by_group(g2a["lpips_rk_min"], rk_keys)
    lpips_rf_z = z_by_group(g2a["lpips_rf_min"], rk_keys)

    is_cursive = slots == "怀素_草"
    is_huizong = slots == "宋徽宗_楷"
    is_unrec = np.array(["unrecoverable_klein_corrupt" in a for a in actions])
    is_rej_qc = np.array(["restore_rejected_qc" in a for a in actions])

    # Pure visual / perceptual / generative risk cohorts (ZERO OCR dependence!)
    s4_high_fm = g2b["s4_fm_z_detrend"] > 2.8
    s4_neg_writer = g2b["s4_writer_gain"] < -0.025
    lpips_outlier = (lpips_rf_z > 2.5) | (lpips_rk_z > 2.8)
    klein_morph_bad = (col1("klein_iou") < 0.35) | (col1("klein_hallucination_rate") > 0.40) | (col1("klein_ink_retention") < 0.45)
    visual_defect = (
        (col5("border_touch_sides") >= 2)
        | (col5("border_ink_px") >= 40)
        | (col5("cc_edge_isolated_area") >= 250)
        | (col5("bg_std") >= 12.0)
        | (col5("border_mean") < 232.0)
        | (col5("grad_p95") < 100.0)
        | (col5("ink_ratio_bin") < 0.012)
        | (col5("ink_ratio_bin") > 0.50)
        | (g2a["raw_red_frac"] > 0.02)
    )
    eval_leak = g1a["eval_same_cos"] >= 0.94

    # Auxiliary non-cursive semantic divergence (strictly excluded for cursive!)
    in_vocab = g1a["label_id"] > 0
    aux_noncursive_corrupt = (
        (~is_cursive) & in_vocab
        & (g1a["raw_top1_id"] == g1a["label_id"])
        & (g1a["final_top1_id"] != g1a["label_id"])
        & (g1a["raw_label_prob"] >= 0.75)
        & (g1a["final_label_prob"] < 0.15)
    )
    aux_noncursive_both_bad = (
        (~is_cursive) & in_vocab
        & (~(g1a["final_top5_ids"] == g1a["label_id"][:, None]).any(axis=-1))
        & (~(g1a["raw_top5_ids"] == g1a["label_id"][:, None]).any(axis=-1))
        & (g1a["final_top1_prob"] >= 0.90)
        & (g1a["raw_top1_prob"] >= 0.90)
    )

    cohorts = {
        "all_huaisu_cursive": is_cursive,
        "all_huizong_thin": is_huizong,
        "all_unrec_690": is_unrec,
        "all_rej_qc_2774": is_rej_qc,
        "s4_high_fm": s4_high_fm,
        "s4_neg_writer": s4_neg_writer,
        "lpips_outlier": lpips_outlier,
        "klein_morph_bad": klein_morph_bad,
        "visual_defect": visual_defect,
        "eval_leak_94": eval_leak,
        "aux_noncursive_corrupt": aux_noncursive_corrupt,
        "aux_noncursive_both_bad": aux_noncursive_both_bad,
    }
    union = np.zeros(n, dtype=bool)
    for m in cohorts.values():
        union |= m

    # Stratified random sample of "clean bulk" across all 9 slots for VLM calibration & surrogate training
    rng = np.random.default_rng(args.seed)
    clean_sample = np.zeros(n, dtype=bool)
    for sl in sorted(set(slots)):
        pool = np.where((slots == sl) & (~union))[0]
        k = min(args.clean_sample_per_slot, len(pool))
        if k > 0:
            clean_sample[rng.choice(pool, size=k, replace=False)] = True
    cohorts["stratified_clean_bulk"] = clean_sample
    union |= clean_sample

    sel_idxs = np.where(union)[0].astype(np.int32)
    np.save(args.out_dir / "g3a_vlm_pair_indices.npy", sel_idxs)
    np.savez(
        args.out_dir / "g3a_cohort_masks.npz",
        lpips_rk_z=lpips_rk_z, lpips_rf_z=lpips_rf_z,
        **{k: v.astype(np.uint8) for k, v in cohorts.items()},
    )
    summary = {
        "total_dataset": n,
        "selected_for_qwen3vl_8b": int(len(sel_idxs)),
        "selected_pct": round(100.0 * len(sel_idxs) / n, 2),
        "cohort_counts": {k: int(v.sum()) for k, v in cohorts.items()},
        "by_slot_selected": {sl: int((union & (slots == sl)).sum()) for sl in sorted(set(slots))},
    }
    (args.out_dir / "g3a_cohort_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
