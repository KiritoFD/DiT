"""Sample fixed v2 validation identities from trained F0/F1 checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw

from tools.field_fm.model import FieldUNet


def heun(model: FieldUNet, clean_channels: int, seed: int, steps: int, device: torch.device) -> np.ndarray:
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(1, clean_channels, 128, 128, device=device, generator=generator)
    times = torch.linspace(1, 0, steps + 1, device=device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(steps):
            t0, t1 = times[i], times[i + 1]
            t = t0.expand(1)
            v0 = model(x, t)
            predictor = x + (t1 - t0) * v0
            v1 = model(predictor, t1.expand(1))
            x = x + (t1 - t0) * (v0 + v1) * 0.5
    return x[0].float().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--f0", type=Path, required=True)
    parser.add_argument("--f1", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=9012)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("F0/F1 sampling requires CUDA")
    device = torch.device("cuda")
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    manifest = pq.read_table(args.metadata.parent / metadata["manifest_path"]).to_pylist()
    valid = np.load(args.metadata.parent / metadata["valid_bitmap"], allow_pickle=False)
    identities = json.loads(args.rows.read_text(encoding="utf-8"))
    rows = {int(row["row_id"]): row for row in manifest}
    clean_mmap = np.memmap(args.metadata.parent / metadata["mmap_path"], dtype=np.int8,
                           mode="r", shape=tuple(metadata["shape"]))
    scales = np.asarray(metadata["scale"], dtype=np.float32)[:, None, None]
    f0_state = torch.load(args.f0, map_location="cpu", weights_only=False)
    f1_state = torch.load(args.f1, map_location="cpu", weights_only=False)
    f0 = FieldUNet(1, 64).to(device, memory_format=torch.channels_last).eval()
    f1 = FieldUNet(5, 64).to(device, memory_format=torch.channels_last).eval()
    f0.load_state_dict(f0_state["model"], strict=True)
    f1.load_state_dict(f1_state["model"], strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    columns = 4
    cell_w, cell_h = 4 * 136, 192
    rows_n = (len(identities) + columns - 1) // columns
    panel = Image.new("RGB", (columns * cell_w, rows_n * cell_h), (246, 242, 235))
    draw = ImageDraw.Draw(panel)
    records = []
    for i, identity in enumerate(identities):
        row_id = int(identity["row_id"])
        row = rows[row_id]
        if not valid[row_id] or row["split"] != "val":
            raise ValueError(f"row_id {row_id} is not a valid v2 validation row")
        seed = args.seed + i
        clean = (clean_mmap[row_id].astype(np.float32) - np.asarray(metadata["zero_point"])[:, None, None]) * scales
        f0_out = heun(f0, 1, seed, args.steps, device)
        f1_out = heun(f1, 5, seed, args.steps, device)
        samples = {"row_id": row_id, "seed": seed, "f0_I": f0_out[0], "f1": f1_out,
                   "gt": row["image_path"], "f0_step": int(f0_state["step"]),
                   "f1_step": int(f1_state["step"])}
        np.savez_compressed(args.output / f"row_{row_id}_fields.npz", **samples)
        display = (1 - np.clip(f0_out[0], 0, 1), 1 - np.clip(f1_out[0], 0, 1),
                   np.clip(f1_out[1], 0, 1), np.clip((f1_out[4] + 1) / 2, 0, 1))
        cell_x, cell_y = (i % columns) * 4 * 136, (i // columns) * cell_h
        draw.text((cell_x + 2, cell_y + 2),
                  f"{row['character']} W{row['writer_id']} S{row['script_id']} row{row_id} seed{seed}",
                  fill=(0, 0, 0))
        for col, array in enumerate((1 - np.clip(clean[0], 0, 1), *display)):
            tile = Image.fromarray(np.clip(array * 255, 0, 255).astype(np.uint8)).convert("RGB")
            tile = tile.resize((128, 128), Image.Resampling.LANCZOS)
            x = cell_x + col * 136
            panel.paste(tile, (x, cell_y + 24))
            draw.text((x + 2, cell_y + 9), ("GT", "F0", "F1-I", "F1-S", "F1-D")[col], fill=(0, 0, 0))
        records.append({"row_id": row_id, "character": row["character"],
                        "writer_id": int(row["writer_id"]), "script_id": int(row["script_id"]),
                        "seed": seed, "steps": args.steps, "sampler": "Heun",
                        "field_mode": "unconditional F0/F1; v2 geometry supervision",
                        "f0_step": int(f0_state["step"]), "f1_step": int(f1_state["step"]),
                        "direction_median": float(np.median(np.hypot(clean[2], clean[3])[clean[1] > .5]))})
    panel.save(args.output / "F0_F1_fields_panel.png")
    (args.output / "field_panel_manifest.json").write_text(
        json.dumps({"seed": args.seed, "steps": args.steps, "sampler": "Heun",
                    "records": records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"panel": str(args.output / "F0_F1_fields_panel.png"),
                      "rows": len(records), "f0_step": f0_state["step"],
                      "f1_step": f1_state["step"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
