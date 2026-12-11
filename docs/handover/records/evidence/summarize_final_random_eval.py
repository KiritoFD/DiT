"""Aggregate production-weighted random panels and paired checkpoint deltas."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ("ssim", "lpips", "ink_ssim", "ink_iou", "skel_iou", "frag_ratio", "hole_pred", "hole_gt", "soft_ink_ratio", "gt_soft_mass")
REPEATS = 3000
SEED = 20261206


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def weighted_mean(values, weights):
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    return float(np.dot(values, weights) / weights.sum())


def stratified_cluster_bootstrap(rows, value_key, repeats, seed):
    slots = defaultdict(lambda: defaultdict(list))
    for row in rows:
        slots[f"{row['calligrapher']}/{row['script']}"][row["source_img_id"]].append(row)
    target_slot_mass = {}
    grouped = {}
    for slot, clusters in slots.items():
        keys = sorted(clusters)
        cluster_weights = np.asarray([sum(float(row["eval_weight"]) for row in clusters[key]) for key in keys])
        cluster_values = np.asarray([
            weighted_mean([float(row[value_key]) for row in clusters[key]],
                          [float(row["eval_weight"]) for row in clusters[key]]) for key in keys
        ])
        target_slot_mass[slot] = float(cluster_weights.sum())
        grouped[slot] = (cluster_weights / cluster_weights.sum(), cluster_values, len(keys))
    total_mass = sum(target_slot_mass.values())
    target_slot_mass = {slot: mass / total_mass for slot, mass in target_slot_mass.items()}
    rng = np.random.default_rng(seed)
    samples = np.zeros(repeats, dtype=np.float64)
    for slot, (probabilities, values, cluster_count) in grouped.items():
        draws = rng.choice(cluster_count, size=(repeats, cluster_count), replace=True, p=probabilities)
        samples += target_slot_mass[slot] * values[draws].mean(axis=1)
    return float(np.quantile(samples, .025)), float(np.quantile(samples, .975))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    candidates = json.loads((root / "checkpoints_manifest.json").read_text(encoding="utf-8"))["candidates"]
    panel_manifest = json.loads((root / "panels_manifest.json").read_text(encoding="utf-8"))
    plan = read_csv(root / "_unused.csv") if False else None
    panel_names = ("train_sampler", "heldout_supported", "heldout_unsupported")
    records = []
    row_cache = {}
    for candidate in candidates:
        for panel in panel_names:
            directory = root / "results" / candidate["name"] / panel
            complete_path = directory / "complete.json"
            if not complete_path.is_file():
                continue
            complete = json.loads(complete_path.read_text(encoding="utf-8"))
            if complete["identity"]["checkpoint_sha256"] != candidate["sha256"]:
                raise ValueError(f"Checkpoint SHA mismatch in {directory}")
            eval_rows = read_csv(directory / "eval_stdskel_batch.csv")
            source_rows = read_csv(panel_manifest["panels"][panel]["path"])
            if len(eval_rows) != len(source_rows):
                raise ValueError(f"Evaluation row count mismatch in {directory}")
            joined = []
            for result, source in zip(eval_rows, source_rows):
                if int(result["img_id"]) != int(source["img_id"]) or result["set"] != panel:
                    raise ValueError(f"Evaluation identity mismatch in {directory}")
                joined.append({
                    **result,
                    "source_img_id": source["source_img_id"],
                    "draw_index": source["draw_index"],
                    "noise_replicate": source["noise_replicate"],
                    "eval_weight": source["eval_weight"],
                    "calligrapher": source["calligrapher"],
                    "script": source["script"],
                    "character": source["character"],
                })
            summary = {
                "candidate": candidate["name"],
                "group": candidate["group"],
                "step": candidate["step"],
                "checkpoint": candidate["checkpoint"],
                "sha256": candidate["sha256"],
                "vae": candidate["vae"] or "checkpoint_default",
                "panel": panel,
                "n_generated": len(joined),
                "unique_source_images": len({row["source_img_id"] for row in joined}),
                "metrics": {},
                "bootstrap95": {},
                "slot_metrics": {},
                "near_blank_rate": float(complete["result"][panel]["near_blank_rate"]),
            }
            for metric in METRICS:
                summary["metrics"][metric] = weighted_mean([float(row[metric]) for row in joined],
                                                            [float(row["eval_weight"]) for row in joined])
                low, high = stratified_cluster_bootstrap(joined, metric, REPEATS,
                                                         SEED + int(candidate["step"]) + len(panel) + len(metric))
                summary["bootstrap95"][metric] = {"low": low, "high": high}
            by_slot = defaultdict(list)
            for row in joined:
                by_slot[f"{row['calligrapher']}/{row['script']}"] .append(row)
            for slot, rows in by_slot.items():
                summary["slot_metrics"][slot] = {
                    metric: weighted_mean([float(row[metric]) for row in rows],
                                          [float(row["eval_weight"]) for row in rows])
                    for metric in METRICS
                }
            records.append(summary)
            row_cache[(candidate["name"], panel)] = joined

    baselines = {"train_sampler": "pair_110k", "heldout_supported": "pair_110k", "heldout_unsupported": "pair_110k"}
    paired_deltas = []
    for summary in records:
        baseline_name = baselines[summary["panel"]]
        if summary["candidate"] == baseline_name:
            continue
        key = (summary["candidate"], summary["panel"])
        base_key = (baseline_name, summary["panel"])
        if key not in row_cache or base_key not in row_cache:
            continue
        left, right = row_cache[key], row_cache[base_key]
        if len(left) != len(right):
            raise ValueError(f"Paired panel size mismatch for {key}")
        deltas = []
        for candidate_row, baseline_row in zip(left, right):
            if candidate_row["img_id"] != baseline_row["img_id"]:
                raise ValueError(f"Paired sample mismatch for {key}")
            deltas.append({**candidate_row, **{metric: float(candidate_row[metric]) - float(baseline_row[metric]) for metric in METRICS}})
        delta_summary = {"candidate": summary["candidate"], "baseline": baseline_name, "panel": summary["panel"], "metrics": {}, "bootstrap95": {}}
        for metric in METRICS:
            delta_summary["metrics"][metric] = weighted_mean([row[metric] for row in deltas],
                                                              [float(row["eval_weight"]) for row in deltas])
            low, high = stratified_cluster_bootstrap(deltas, metric, REPEATS,
                                                     SEED + int(summary["step"]) + len(metric) + 173)
            delta_summary["bootstrap95"][metric] = {"low": low, "high": high}
        paired_deltas.append(delta_summary)

    metrics_csv = root / "metrics_summary.csv"
    fields = ["candidate", "group", "step", "checkpoint", "sha256", "vae", "panel", "n_generated", "unique_source_images"] + list(METRICS) + ["near_blank_rate"]
    with metrics_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({**{key: record[key] for key in fields[:9]}, **record["metrics"], "near_blank_rate": record["near_blank_rate"]})
    result = {"records": records, "paired_deltas_vs_pair110": paired_deltas, "bootstrap_repeats": REPEATS,
              "selection_rule": "Pareto comparison on supported heldout panel; minimize LPIPS, maximize SSIM/Ink-IoU/tolerant structure, minimize abs(Frag-1), ink calibration error, and near-blank rate; no single scalar best score."}
    (root / "metrics_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("summarized", len(records), "panel-candidate rows", "paired contrasts", len(paired_deltas))


if __name__ == "__main__":
    main()
