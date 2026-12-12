"""Probe a frozen Fsoft on retained generated pair110 images (no training)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from tools.fsoft_distill.model import FSoftUNet, decode_fields


def main() -> None:
    root = Path("runs/kg_s4_agile")
    source_dir = root / "field_fm_structure_v2/comparison/pair110_balanced"
    checkpoint_path = root / "fsoft_structure_v2/latest.pt"
    output_dir = root / "single_trunk/fsoft_pair110_probe"
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((root / "cache/geometry_structure_v2/metadata.json").read_text())
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = FSoftUNet(base_channels=int(checkpoint["config"]["base_channels"]))
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.cuda().eval()
    rows = []
    tiles = []
    for path in sorted(source_dir.glob("row_*.png")):
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
        rgb_tensor = torch.from_numpy(np.asarray(rgb).copy()).cuda().float().div_(255.0)
        gray = rgb_tensor.mean(2, keepdim=True).permute(2, 0, 1).unsqueeze(0)
        x = gray.detach().requires_grad_(True)
        pred = decode_fields(model(x))
        input_grad = torch.autograd.grad(pred[:, 0].mean(), x)[0]
        if not torch.isfinite(pred).all() or not torch.isfinite(input_grad).all():
            raise RuntimeError(f"non-finite Fsoft output/gradient for {path.name}")
        if float(input_grad.abs().max()) <= 0:
            raise RuntimeError(f"Fsoft input gradient is zero for {path.name}")
        hard = torch.from_numpy(np.asarray(rgb.convert("L"), dtype=np.float32).copy()).cuda()[None, None].div_(255.0)
        hard_i = 1.0 - hard
        with torch.no_grad():
            summary = {"row_id": int(path.stem.split("_")[1]), "file": path.name,
                       "input_ink_fraction": float(hard_i.mean()),
                       "fhard_skeleton_fraction": float((hard_i >= 0.5).float().mean()),
                       "fsoft_ink_mean": float(pred[0, 0].mean()),
                       "fsoft_skeleton_mean": float(pred[0, 1].mean()),
                       "fsoft_ink_fraction_ge_05": float((pred[0, 0] >= 0.5).float().mean()),
                       "input_gradient_abs_mean": float(input_grad.abs().mean()),
                       "input_gradient_abs_max": float(input_grad.abs().max())}
        rows.append(summary)
        panels = [rgb.convert("L"), Image.fromarray((hard_i[0, 0].cpu().numpy() * 255).astype(np.uint8)),
                  Image.fromarray((pred[0, 0].detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)),
                  Image.fromarray((pred[0, 1].detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8))]
        tiles.extend(panels)
    if len(rows) != 12:
        raise ValueError(f"expected the retained 12 matched pair110 panel images, got {len(rows)}")
    tile = Image.new("L", (4 * 128, len(rows) * 128), 255)
    for index, image in enumerate(tiles):
        tile.paste(image, ((index % 4) * 128, (index // 4) * 128))
    tile.save(output_dir / "pair110_fsoft_4column.png")
    result = {"checkpoint": str(checkpoint_path), "checkpoint_step": checkpoint["step"],
              "checkpoint_epoch": checkpoint["epoch"], "geometry_metadata": metadata,
              "source_dir": str(source_dir), "rows": rows,
              "limitations": ["12 retained pair110 images, not 16", "no t=0.3 one-step decode was retained"],
              "output_panel": str(output_dir / "pair110_fsoft_4column.png")}
    (output_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"n": len(rows), "fsoft_ink_mean": float(np.mean([row["fsoft_ink_mean"] for row in rows])),
                      "fsoft_skeleton_mean": float(np.mean([row["fsoft_skeleton_mean"] for row in rows])),
                      "gradient_abs_mean": float(np.mean([row["input_gradient_abs_mean"] for row in rows])),
                      "panel": result["output_panel"], "limitations": result["limitations"]}, indent=2))


if __name__ == "__main__":
    main()
