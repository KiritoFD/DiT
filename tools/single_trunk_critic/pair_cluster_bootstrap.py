"""Paired source-group bootstrap for the frozen Wave2 best checkpoints."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tools.single_trunk_critic.config import Config
from tools.single_trunk_critic.data import FieldDataset
from tools.single_trunk_critic.model import SingleTrunkCritic
from tools.single_trunk_critic.train import model_input, move_batch


@torch.inference_mode()
def cluster_counts(arm: str, root: Path, metadata: Path, device: str) -> tuple[list[int], dict[int, tuple[int, int]]]:
    cfg = Config.from_json(root / arm / "config.json")
    dataset = FieldDataset(metadata, "val", arm)
    model = SingleTrunkCritic(len(dataset.writer_map)).to(device)
    payload = torch.load(root / arm / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=2,
                        pin_memory=True, persistent_workers=True)
    groups: dict[tuple[int, int], list[tuple[int, int, list[float], int]]] = {}
    for raw in loader:
        batch = move_batch(raw, torch.device(device))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(model_input(batch["features"], dataset.channels))["writer_logits"].float().cpu().tolist()
        for index, row_id in enumerate(batch["row_id"].tolist()):
            key = int(batch["script_raw"][index]), int(batch["character_id"][index])
            groups.setdefault(key, []).append((int(batch["writer"][index]), int(batch["writer_raw"][index]), logits[index],
                                                int(batch["source_group_id"][index])))
    counts: dict[int, list[int]] = {}
    for rows in groups.values():
        for i, (left_slot, left_raw, left_logits, source_group) in enumerate(rows):
            for right_slot, right_raw, right_logits, _ in rows[i + 1:]:
                if left_raw == right_raw:
                    continue
                value = counts.setdefault(source_group, [0, 0])
                value[0] += int(left_logits[left_slot] > left_logits[right_slot])
                value[0] += int(right_logits[right_slot] > right_logits[left_slot])
                value[1] += 2
    dataset.close()
    return sorted(counts), {key: tuple(value) for key, value in counts.items()}


def main() -> None:
    root = Path("runs/kg_s4_agile/single_trunk")
    metadata = Path("runs/kg_s4_agile/cache/geometry_structure_v2/metadata.json")
    arms = ("M_img", "M_T", "M_full")
    counts = {arm: cluster_counts(arm, root, metadata, "cuda") for arm in arms}
    group_ids = counts["M_img"][0]
    if any(counts[arm][0] != group_ids for arm in arms):
        raise ValueError("best checkpoints do not cover identical held-out source groups")
    draws = np.asarray([[counts[arm][1][group][0], counts[arm][1][group][1]]
                        for arm in arms for group in group_ids], dtype=np.float64).reshape(len(arms), len(group_ids), 2)
    rng = np.random.default_rng(20261212)
    indices = rng.integers(0, len(group_ids), size=(10000, len(group_ids)))
    sampled = draws[:, indices, :].sum(axis=2)
    ratios = sampled[:, :, 0] / sampled[:, :, 1]
    results = {"cluster": "source_group_id (work-group split)", "groups": len(group_ids),
               "bootstrap_replicates": len(indices), "seed": 20261212, "arms": {}, "paired_deltas_vs_M_img": {}}
    for index, arm in enumerate(arms):
        point = draws[index, :, 0].sum() / draws[index, :, 1].sum()
        results["arms"][arm] = {"pair_2afc": float(point),
                                "cluster_bootstrap_ci95": np.quantile(ratios[index], [.025, .975]).tolist()}
        if arm == "M_img":
            continue
        delta = ratios[index] - ratios[0]
        results["paired_deltas_vs_M_img"][arm] = {
            "difference": float(point - results["arms"]["M_img"]["pair_2afc"]),
            "cluster_bootstrap_ci95": np.quantile(delta, [.025, .975]).tolist()}
    output = root / "pair_cluster_bootstrap.json"
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
