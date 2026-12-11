"""Emit the ordered checkpoint × train/validation evaluation plan as TSV."""
import csv
import json
from pathlib import Path

ROOT = Path("/root/Workspace/DiT")
BASE = ROOT / "assets/flux-full"
OUT = BASE / "final_random_eval_20261206"


def main():
    candidates = json.loads((OUT / "checkpoints_manifest.json").read_text(encoding="utf-8"))["candidates"]
    panels = json.loads((OUT / "panels_manifest.json").read_text(encoding="utf-8"))["panels"]
    plan = []
    for candidate in candidates:
        for panel in ("train_sampler", "heldout_supported"):
            plan.append((candidate["name"], candidate["checkpoint"], panel,
                         panels[panel]["path"], candidate["vae"] or "-"))
    ood_names = {"flux_full_100k", "pair_110k", "patchgan_115k", "qwen_topology_115k", "qwen_area_matched_115k"}
    for candidate in candidates:
        if candidate["name"] in ood_names:
            panel = "heldout_unsupported"
            plan.append((candidate["name"], candidate["checkpoint"], panel,
                         panels[panel]["path"], candidate["vae"] or "-"))
    path = OUT / "evaluation_plan.tsv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerows(plan)
    print("candidates", len(candidates), "runs", len(plan), "manifest", path)


if __name__ == "__main__":
    main()
