import csv
import numpy as np

from tools.stroke_repair.evaluate import image_metrics

data = np.load("runs/stroke_repair/manual_review/images.npz")
gt, parent, repaired = data["gt"], data["parent"], data["candidate"]
for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
    output = np.clip(parent.astype(np.float32) + alpha * (repaired.astype(np.float32) - parent), 0, 255).round().astype(np.uint8)
    values = [image_metrics(output[i], gt[i]) for i in range(len(gt))]
    print(alpha, {key: round(float(np.mean([v[key] for v in values])), 5)
                  for key in ("endpoints", "branches", "fragments", "spur_proxy", "short_gap_pairs",
                              "ink_mass", "width_p50", "missing_skeleton_1px", "extra_ink_ratio")})
