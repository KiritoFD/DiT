"""Reuse fixed generated images to calibrate RepairNet V2 detection threshold."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.stroke_repair.evaluate import image_metrics
from tools.stroke_repair.repair_net_v2 import RepairNetV2, build_features, correction


def main():
    root = Path("runs/stroke_repair")
    checkpoint = torch.load(root / "repair_net_v2/checkpoints/0005000.pt", map_location="cpu", weights_only=False)
    images = np.load(root / "eval_repair_v2/images.npz")
    parent, gt = images["parent"], images["gt"]
    thresholds = (0.7, 0.8, 0.9, 0.95, 0.99)
    if not torch.cuda.is_available():
        raise RuntimeError("Threshold sweep requires CUDA")
    model = RepairNetV2(tuple(checkpoint["config"]["channels"])).cuda().eval().requires_grad_(False)
    model.load_state_dict(checkpoint["model"], strict=True)
    outputs = {t: [] for t in thresholds}
    active_counts = {t: [] for t in thresholds}
    with torch.inference_mode():
        for start in range(0, len(parent), 8):
            batch = parent[start:start + 8]
            features = torch.from_numpy(np.stack([build_features(1 - gray.astype(np.float32) / 255)
                                                  for gray in batch])).cuda().float().to(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(features)
            probability = prediction[:, :1].float().sigmoid()
            delta = correction(prediction).float()
            probability = probability[:, 0].cpu().numpy()
            delta = delta[:, 0].cpu().numpy()
            source_np = 1 - batch.astype(np.float32) / 255
            for threshold in thresholds:
                active = probability >= threshold
                gray = batch.copy()
                proposed = np.clip((1 - np.clip(source_np + delta, 0, 1)) * 255, 0, 255).round().astype(np.uint8)
                gray[active] = proposed[active]
                outputs[threshold].extend(gray)
                active_counts[threshold].extend(active.mean((1, 2)).tolist())
    result = {"parent": {key: float(np.mean([image_metrics(x, y)[key] for x, y in zip(parent, gt)]))
                          for key in ("endpoints", "branches", "fragments", "spur_proxy", "short_gap_pairs",
                                      "ink_mass", "width_p50", "missing_skeleton_1px", "extra_ink_ratio")}}
    for threshold in thresholds:
        candidate = np.stack(outputs[threshold])
        means = {key: float(np.mean([image_metrics(x, y)[key] for x, y in zip(candidate, gt)]))
                 for key in result["parent"]}
        result[str(threshold)] = dict(active_fraction=float(np.mean(active_counts[threshold])), means=means,
                                      delta={key: means[key] - result["parent"][key] for key in means})
        np.savez_compressed(root / f"repair_net_v2_threshold_{threshold:.2f}.npz", candidate=candidate)
    (root / "repair_net_v2_threshold_sweep.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
