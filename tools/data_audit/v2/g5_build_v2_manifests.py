"""Build conservative v2 tiers and a versioned selected-image manifest."""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--audit-root", type=Path, default=Path("/root/Workspace/DiT/data_audit"))
    p.add_argument("--v2-dir", type=Path, default=Path("/root/Workspace/DiT/data_audit/deep_clean_v2"))
    p.add_argument("--train-csv", type=Path, default=Path("/root/Workspace/DiT/assets/flux-full/train.csv"))
    p.add_argument("--pair-npz", type=Path, required=True)
    p.add_argument("--surrogate-npz", type=Path, required=True)
    p.add_argument("--trio-npz", type=Path, required=True)
    p.add_argument("--gold-grade", type=float, default=4.0)
    p.add_argument("--silver-grade", type=float, default=3.5)
    p.add_argument("--workers", type=int, default=16)
    return p.parse_args()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def load_v1_tiers(audit_root):
    tiers = {}
    for tier in ("gold", "silver", "bronze", "reject"):
        for row in read_csv(audit_root / f"manifests/{tier}.csv"):
            tiers[row["img_id"]] = tier.title()
    return tiers


def load_manual_verdicts(path):
    return {r["img_id"]: r["verdict"] for r in read_csv(path)}


def load_pair_scores(path, n):
    z = np.load(path, allow_pickle=False)
    assert len(z["row_idx"]) == len(np.unique(z["row_idx"]))
    scores = np.full((n, 5), np.nan, dtype=np.float32)
    scores[z["row_idx"].astype(np.int32)] = z["scores"]
    return scores, [str(v) for v in z["axis_names"]]


def load_trio_scores(path, n):
    z = np.load(path, allow_pickle=False)
    winner = np.zeros(n, dtype=np.uint8)
    grade = np.full(n, np.nan, dtype=np.float32)
    winner[z["row_idx"].astype(np.int32)] = z["w_pred"]
    grade[z["row_idx"].astype(np.int32)] = z["scores"][:, 1]
    return winner, grade


def union_find_groups(n, edges):
    parent = np.arange(n, dtype=np.int32)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return [g for g in groups.values() if len(g) > 1]


def link_selected(tasks):
    src, dst = tasks
    if dst.exists():
        assert os.path.samefile(src, dst), (src, dst)
        return
    os.link(src, dst)


def main():
    args = parse_args()
    rows = read_csv(args.audit_root / "manifests/master.csv")
    source_rows = {r["img_id"]: r for r in read_csv(args.train_csv)}
    assert len(rows) == len(source_rows) == 124486
    v1_tiers = load_v1_tiers(args.audit_root)
    manual = load_manual_verdicts(args.v2_dir / "unrecoverable_klein_final_round1.csv")
    pair, pair_axes = load_pair_scores(args.pair_npz, len(rows))
    surrogate = np.load(args.surrogate_npz, allow_pickle=False)
    assert np.array_equal(surrogate["row_idx"], np.arange(len(rows)))
    assert list(surrogate["axis_names"]) == pair_axes
    trio_w, trio_q = load_trio_scores(args.trio_npz, len(rows))
    g1 = np.load(args.v2_dir / "g1a_duguang_audit.npz", allow_pickle=False)
    g2b = np.load(args.v2_dir / "g2b_s4_audit.npz", allow_pickle=False)
    cohorts = np.load(args.v2_dir / "g3a_cohort_masks.npz", allow_pickle=False)

    direct = np.isfinite(pair[:, 0])
    qc = np.where(direct[:, None], pair, surrogate["scores"])
    qc_source = np.where(direct, "qwen3vl_direct", "grouped_surrogate")
    effective_q = np.where(np.isfinite(trio_q), trio_q, qc[:, 4])
    slots = np.array([r["slot_name"] for r in rows])
    writer_floor = {}
    for slot in sorted(set(slots)):
        writer_floor[slot] = float(np.percentile(g2b["s4_writer_gain"][slots == slot], 25))

    selected_source = np.full(len(rows), "final_v1", dtype="U16")
    selected_source[trio_w == 1] = "restoration_v2"
    selected_path = np.empty(len(rows), dtype=object)
    for i, row in enumerate(rows):
        if selected_source[i] == "restoration_v2":
            selected_path[i] = str(args.v2_dir / "restored_v2_candidates" / f"{row['img_id']}.png")
        else:
            selected_path[i] = str(args.audit_root / "cleaned_images" / f"{row['img_id']}.png")
        assert Path(selected_path[i]).is_file(), selected_path[i]

    tier = np.empty(len(rows), dtype=object)
    reason = np.empty(len(rows), dtype=object)
    flags = np.empty(len(rows), dtype=object)
    tier_rank = {"Gold": 0, "Silver": 1, "Bronze": 2, "Reject": 3}
    for i, row in enumerate(rows):
        img_id = row["img_id"]
        d, b, p, u, q = qc[i]
        eq = float(effective_q[i])
        v1 = v1_tiers[img_id]
        source_known = row["dataset_group"] != "flux"
        row_flags = [x for x in row["quality_flags"].split(";") if x]
        has_trio = trio_w[i] != 0
        chosen_is_restored = selected_source[i] == "restoration_v2"
        manual_ok = manual.get(img_id) != "needs_source"

        if trio_w[i] == 4 or manual.get(img_id) == "reject":
            tier[i], reason[i] = "Reject", "vlm_trio_both_unusable_or_manual_reject"
        elif has_trio:
            clean_choice = trio_w[i] in {1, 2, 3}
            direct_defect = False if chosen_is_restored else (d > 1.0 or b > 0.5 or p > 0.5)
            gold_ok = (
                v1 == "Silver" and source_known and clean_choice and eq >= args.gold_grade
                and manual_ok and not row_flags and g1["eval_same_cos"][i] < 0.94
                and g1["cell_dup97"][i] == 0
                and g2b["s4_writer_gain"][i] >= writer_floor[slots[i]]
            )
            recovered_bronze = v1 == "Bronze" and trio_w[i] == 1 and eq >= 4.0
            silver_ok = (
                (v1 in {"Silver", "Reject"} or recovered_bronze) and source_known and clean_choice
                and manual_ok and eq >= args.silver_grade and not direct_defect and g1["eval_same_cos"][i] < 0.94
            )
            if gold_ok:
                tier[i], reason[i] = "Gold", "direct_vlm_trio_gold_gate"
            elif silver_ok:
                tier[i], reason[i] = "Silver", "direct_vlm_trio_silver_gate"
            else:
                tier[i], reason[i] = "Bronze", "direct_vlm_trio_risk_or_provenance_hold"
        elif direct[i]:
            gold_ok = (
                v1 == "Silver" and source_known and d <= 0.5 and b <= 0.0 and p <= 0.0
                and manual_ok and q >= args.gold_grade and not row_flags and g1["eval_same_cos"][i] < 0.94
                and g1["cell_dup97"][i] == 0
                and g2b["s4_writer_gain"][i] >= writer_floor[slots[i]]
            )
            silver_ok = (
                v1 == "Silver" and source_known and d <= 1.0 and b <= 0.5 and p <= 0.5
                and manual_ok and q >= args.silver_grade and g1["eval_same_cos"][i] < 0.94
            )
            if gold_ok:
                tier[i], reason[i] = "Gold", "direct_vlm_pair_gold_gate"
            elif silver_ok:
                tier[i], reason[i] = "Silver", "direct_vlm_pair_silver_gate"
            else:
                tier[i], reason[i] = "Bronze", "direct_vlm_pair_risk_or_provenance_hold"
        else:
            silver_ok = (
                v1 == "Silver" and source_known and d <= 1.0 and b <= 0.5 and p <= 0.5
                and manual_ok and q >= args.silver_grade and g1["eval_same_cos"][i] < 0.94 and g1["cell_dup97"][i] == 0
            )
            if silver_ok:
                tier[i], reason[i] = "Silver", "surrogate_visual_qc_pass_v1_silver"
            else:
                tier[i], reason[i] = "Bronze", "surrogate_or_v1_risk_provenance_hold"

        flag_list = []
        if not source_known:
            flag_list.append("SOURCE_WORK_UNKNOWN")
        if g1["eval_same_cos"][i] >= 0.94:
            flag_list.append("EVAL200_NEAR_DUPLICATE_HOLDOUT")
        if manual.get(img_id) == "needs_source":
            flag_list.append("MANUAL_NEEDS_SOURCE")
        flag_list.extend(row_flags)
        flags[i] = ";".join(dict.fromkeys(flag_list))

    edges = []
    for i in np.where(g1["cell_dup97"] > 0)[0]:
        j = int(g1["cell_nn_idx"][i])
        if j >= 0 and slots[i] == slots[j] and rows[i]["character_literal"] == rows[j]["character_literal"]:
            edges.append((int(i), j))
    duplicate_of = np.full(len(rows), "", dtype=object)
    duplicate_groups = union_find_groups(len(rows), edges)
    for group in duplicate_groups:
        rep = min(group, key=lambda i: (tier_rank[tier[i]], -float(effective_q[i]), i))
        for i in group:
            if i != rep:
                duplicate_of[i] = rows[rep]["img_id"]

    out_manifests = args.audit_root / "manifests_v2"
    out_images = args.audit_root / "cleaned_images_v2"
    out_manifests.mkdir(parents=True, exist_ok=True)
    out_images.mkdir(parents=True, exist_ok=True)

    clean_indices = [i for i in range(len(rows)) if tier[i] in {"Gold", "Silver"}]
    tasks = [(selected_path[i], out_images / f"{rows[i]['img_id']}.png") for i in clean_indices]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(link_selected, tasks))

    base_fields = list(rows[0])
    source_fields = list(next(iter(source_rows.values())))
    extra_fields = [
        "v1_tier", "v2_selected_origin", "selected_source_path", "v2_quality_tier", "v2_tier_reason",
        "v2_quality_flags", "near_duplicate_of", "qc_score_source", "qc_d_logodds", "qc_b_logodds",
        "qc_p_logodds", "qc_u_logodds", "qc_q_grade", "effective_q_grade", "trio_winner", "trio_q_grade",
        "pixel_sha256_status",
    ]
    fields = list(dict.fromkeys(base_fields + source_fields + extra_fields))
    out_rows = []
    for i, row in enumerate(rows):
        source = source_rows[row["img_id"]]
        assert row["script_id"] == source["script_id"] and row["character_literal"] == source["character"]
        merged = dict(row)
        merged.update(source)
        merged.update({
            "v1_tier": v1_tiers[row["img_id"]],
            "v2_selected_origin": str(selected_source[i]),
            "selected_source_path": selected_path[i],
            "v2_quality_tier": tier[i],
            "v2_tier_reason": reason[i],
            "v2_quality_flags": flags[i],
            "near_duplicate_of": duplicate_of[i],
            "qc_score_source": qc_source[i],
            "qc_d_logodds": float(qc[i, 0]), "qc_b_logodds": float(qc[i, 1]),
            "qc_p_logodds": float(qc[i, 2]), "qc_u_logodds": float(qc[i, 3]),
            "qc_q_grade": float(qc[i, 4]), "effective_q_grade": float(effective_q[i]),
            "trio_winner": int(trio_w[i]), "trio_q_grade": float(trio_q[i]) if np.isfinite(trio_q[i]) else "",
            "image_path": str(out_images / f"{row['img_id']}.png"),
            "relative_path": f"cleaned_images_v2/{row['img_id']}.png",
            "processing": "v2_visual_qc_selected",
            "quality_tier": tier[i],
        })
        if selected_source[i] == "restoration_v2":
            merged["pixel_sha256"] = ""
            merged["pixel_sha256_status"] = "not_recomputed_by_policy"
        out_rows.append(merged)

    for name in ("Gold", "Silver", "Bronze", "Reject"):
        write_csv(out_manifests / f"{name.lower()}.csv", [r for r in out_rows if r["v2_quality_tier"] == name], fields)
    write_csv(out_manifests / "master_v2.csv", out_rows, fields)
    write_csv(out_manifests / "clean.csv", [r for r in out_rows if r["v2_quality_tier"] in {"Gold", "Silver"}], fields)

    counts = Counter(tier)
    by_slot = defaultdict(Counter)
    for i in range(len(rows)):
        by_slot[slots[i]][tier[i]] += 1
    summary = {
        "total": len(rows), "tier_counts": {k: int(counts[k]) for k in ("Gold", "Silver", "Bronze", "Reject")},
        "clean_rows": len(clean_indices), "selected_restoration_v2": int((selected_source == "restoration_v2").sum()),
        "trio_winner_counts": {str(k): int((trio_w == k).sum()) for k in range(1, 5)},
        "direct_vlm_rows": int(direct.sum()), "surrogate_only_rows": int((~direct).sum()),
        "eval200_holdout_rows": int((g1["eval_same_cos"] >= 0.94).sum()),
        "near_duplicate_groups": len(duplicate_groups),
        "near_duplicate_review_rows": int((duplicate_of != "").sum()),
        "near_duplicate_exclusions": 0,
        "near_duplicate_policy": "review candidates only; no automatic exclusion without exact-pixel or source-identity evidence",
        "source_work_unknown_rows": int(sum(r["dataset_group"] == "flux" for r in rows)),
        "recovered_bronze_to_silver": int(sum(v1_tiers[r["img_id"]] == "Bronze" and tier[i] == "Silver" for i, r in enumerate(rows))),
        "gold_policy": f"direct Qwen3-VL only; grade>={args.gold_grade}; v1 Silver; known source; no risk flags; no eval/near-duplicate; writer affinity>=slot p25",
        "gold_grade_threshold": args.gold_grade, "silver_grade_threshold": args.silver_grade,
        "by_slot": {s: dict(v) for s, v in by_slot.items()},
    }
    (out_manifests / "v2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
