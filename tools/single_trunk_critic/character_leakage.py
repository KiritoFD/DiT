"""Frozen-embedding nearest-centroid character leakage probe for Wave2 checkpoints."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from tools.single_trunk_critic.config import Config
from tools.single_trunk_critic.data import FieldDataset
from tools.single_trunk_critic.model import SingleTrunkCritic
from tools.single_trunk_critic.train import model_input


@torch.inference_mode()
def encode(model, dataset, device, batch_size):
    model.eval()
    geometry = np.memmap(dataset.data_path, dtype=np.int8, mode="r", shape=dataset.shape)
    embeddings = []
    labels = []
    for start in range(0, len(dataset.rows), batch_size):
        rows = dataset.rows[start:start + batch_size]
        ids = np.asarray([row["row_id"] for row in rows], dtype=np.int64)
        fields = (geometry[ids].astype(np.float32) * np.asarray(dataset.meta["scale"], np.float32)[None, :, None, None])
        features = torch.from_numpy(fields[:, list(dataset.channels)].copy()).to(device)
        output = model(model_input(features, dataset.channels))["embedding"].float()
        embeddings.append(output.cpu())
        labels.extend((int(row["script_slot"]), int(row["character_id"])) for row in rows)
    geometry._mmap.close()
    return torch.cat(embeddings), labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", default="runs/kg_s4_agile/cache/geometry_structure_v2/metadata.json")
    parser.add_argument("--models-root", default="runs/kg_s4_agile/single_trunk")
    parser.add_argument("--output", default="runs/kg_s4_agile/single_trunk/character_leakage.json")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    results = {"probe": "train-centroid, held-out-group nearest-cosine character classifier",
               "checkpoint": "best validation-loss checkpoint per arm", "arms": {}}
    for arm in ("M_img", "M_T", "M_full"):
        config_path = Path(args.models_root) / arm / "config.json"
        config = Config.from_json(config_path)
        train = FieldDataset(args.metadata, "train", arm)
        val = FieldDataset(args.metadata, "val", arm)
        model = SingleTrunkCritic(len(train.writer_map)).to(device)
        checkpoint = torch.load(Path(args.models_root) / arm / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"], strict=True)
        train_x, train_keys = encode(model, train, device, args.batch_size)
        val_x, val_keys = encode(model, val, device, args.batch_size)
        sums, counts = defaultdict(lambda: torch.zeros(train_x.shape[1])), defaultdict(int)
        for embedding, key in zip(train_x, train_keys):
            sums[key] += embedding
            counts[key] += 1
        keys = sorted(set(sums) & set(val_keys))
        prototypes = torch.stack([torch.nn.functional.normalize(sums[key] / counts[key], dim=0) for key in keys])
        key_to_idx = {key: index for index, key in enumerate(keys)}
        per_script = {}
        for script in sorted({key[0] for key in keys}):
            indices = [index for index, key in enumerate(val_keys) if key in key_to_idx and key[0] == script]
            classes = [key for key in keys if key[0] == script]
            scores = val_x[indices] @ prototypes[[key_to_idx[key] for key in classes]].T
            # Restrict each row's prediction to the matching script's character prototypes.
            class_to_idx = {key: index for index, key in enumerate(classes)}
            local_targets = torch.tensor([class_to_idx[val_keys[index]] for index in indices])
            accuracy = float((scores.argmax(1) == local_targets).float().mean())
            per_script[str(script)] = {"rows": len(indices), "characters": len(classes), "top1": accuracy}
        result = {"train_rows": len(train), "val_rows": len(val),
                  "eligible_val_rows": sum(key in key_to_idx for key in val_keys),
                  "classes": len(keys), "train_examples_per_class_median": float(np.median([counts[k] for k in keys])),
                  "per_script": per_script}
        result["macro_script_top1"] = float(np.mean([item["top1"] for item in per_script.values()]))
        results["arms"][arm] = result
        print(arm, json.dumps(result), flush=True)
        train.close(); val.close()
    Path(args.output).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
