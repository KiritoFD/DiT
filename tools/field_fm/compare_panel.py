"""Render a fixed, source-identified F0/F1/pair110 comparison panel."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from tools.field_fm.model import FieldUNet


def field_sample(model: FieldUNet, channels: int, seed: int, steps: int, device: torch.device) -> np.ndarray:
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((1, channels, 128, 128), generator=generator, device=device)
    times = torch.linspace(1, 0, steps + 1, device=device)
    for index in range(steps):
        t0, t1 = times[index], times[index + 1]
        dt = t1 - t0
        t = t0.expand(1)
        v0 = model(x, t)
        predictor = x + dt * v0
        v1 = model(predictor, t1.expand(1))
        x = x + dt * (v0 + v1) * 0.5
    return x[0].float().cpu().numpy()


def build_panel(metadata_path: Path, f0_path: Path, f1_path: Path,
                pair110_path: Path, serving_root: Path, output: Path, count: int = 12,
                steps: int = 50, seed: int = 9012) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Field comparison requires CUDA")
    device = torch.device("cuda")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    manifest = pq.read_table(metadata_path.parent / metadata["manifest_path"]).to_pylist()
    valid = np.load(metadata_path.parent / metadata["valid_bitmap"], allow_pickle=False)
    selected = []
    seen = set()
    for row in manifest:
        if row["split"] != "val" or not valid[int(row["row_id"])]:
            continue
        key = (int(row["script_id"]), int(row["writer_id"]), int(row["character_id"]))
        if key in seen:
            continue
        selected.append(row)
        seen.add(key)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"need {count} unique validation identities, found {len(selected)}")

    f0_ck = torch.load(f0_path, map_location="cpu", weights_only=False)
    f1_ck = torch.load(f1_path, map_location="cpu", weights_only=False)
    f0 = FieldUNet(1, 64).to(device, memory_format=torch.channels_last).eval()
    f1 = FieldUNet(5, 64).to(device, memory_format=torch.channels_last).eval()
    f0.load_state_dict(f0_ck["model"], strict=True)
    f1.load_state_dict(f1_ck["model"], strict=True)

    sys.path.insert(0, str(serving_root.resolve()))
    from src.eval.decoder import _get_vae
    from src.unet.io import load as load_unet
    from tools.gradio_ui.app_s4 import generate

    pair, config, checkpoint = load_unet(str(pair110_path), device="cuda", use_ema=True)
    registry = SimpleNamespace(model=pair, cfg=config, ck=checkpoint, device=device)
    vae = _get_vae(device, config.vae_path, config.vae_shift_factor)
    vae.eval().requires_grad_(False)
    geom = np.memmap(metadata_path.parent / metadata["mmap_path"], dtype=np.int8,
                     mode="r", shape=tuple(metadata["shape"]))
    scales = np.asarray(metadata["scale"], dtype=np.float32)[:, None, None]
    source_root = Path(metadata["source_root"])
    font_remap = json.loads((Path(config.font_remap_json)).read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    columns = 4
    rows_per_panel = (count + columns - 1) // columns
    cell_width, cell_height = 4 * 132, 164
    panel = Image.new("RGB", (columns * cell_width, rows_per_panel * cell_height), (245, 241, 233))
    draw = ImageDraw.Draw(panel)
    records = []
    for index, row in enumerate(selected):
        row_id = int(row["row_id"])
        clean = (geom[row_id].astype(np.float32) - np.asarray(metadata["zero_point"])[:, None, None]) * scales
        seed_i = seed + index
        f0_out = field_sample(f0, 1, seed_i, steps, device)[0]
        f1_out = field_sample(f1, 5, seed_i, steps, device)
        char = str(row["character"])
        pair_image, message = generate(
            registry, int(row["writer_id"]), int(font_remap[str(row["script_id"])]),
            steps, 1.0, seed_i, "heun", 0.0, char=char,
            raw_script_id=int(row["script_id"]),
        )
        if pair_image is None:
            raise RuntimeError(f"pair110 failed row_id={row_id}: {message}")
        pair_gray = np.asarray(Image.fromarray(pair_image).convert("L").resize(
            (128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255
        image_path = Path(row["image_path"])
        image_path = image_path if image_path.is_absolute() else source_root / image_path
        with Image.open(image_path) as image:
            gt = np.asarray(image.convert("L").resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255
        predictions = ((1 - np.clip(f0_out, 0, 1),
                        1 - np.clip(f1_out[0], 0, 1),
                        1 - np.clip(pair_gray, 0, 1)))
        images = (gt, *predictions)
        cell_x = (index % columns) * cell_width
        cell_y = (index // columns) * cell_height
        draw.text((cell_x + 2, cell_y + 3),
                  f"{char} writer={row['writer_id']} script={row['script_id']} row={row_id}",
                  fill=(0, 0, 0))
        for column, array in enumerate(images):
            tile = Image.fromarray(np.clip(array * 255, 0, 255).astype(np.uint8)).convert("RGB")
            tile = tile.resize((128, 128), Image.Resampling.LANCZOS)
            x = cell_x + column * 132
            panel.paste(tile, (x, cell_y + 24))
            draw.text((x + 3, cell_y + 10), ("GT", "F0", "F1", "pair110")[column], fill=(0, 0, 0))
        strength = float(np.median(np.hypot(clean[2], clean[3])[clean[1] > 0.5]))
        records.append({"row_id": row_id, "img_id": row.get("img_id"),
                        "writer_id": int(row["writer_id"]), "script_id": int(row["script_id"]),
                        "character_id": int(row["character_id"]), "character": char,
                        "seed": seed_i, "steps": steps, "sampler": "heun",
                        "F0_condition": "unconditional I", "F1_condition": "unconditional five fields",
                        "pair110_condition": "STD + writer + script", "geometry_direction_median": strength,
                        "pair110_message": message})
    panel.save(output / "F0_F1_pair110_panel.png")
    (output / "F0_F1_pair110_manifest.json").write_text(
        json.dumps({"steps": steps, "sampler": "Heun", "base_seed": seed,
                    "comparison_limit": "same validation identity/initial seed; conditions differ by model family",
                    "rows": records}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--f0", type=Path, required=True)
    parser.add_argument("--f1", type=Path, required=True)
    parser.add_argument("--pair110", type=Path, required=True)
    parser.add_argument("--serving-root", type=Path, default=Path("/root/Workspace/DiT-serving-S4"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=9012)
    args = parser.parse_args()
    build_panel(args.metadata, args.f0, args.f1, args.pair110, args.serving_root, args.output,
                args.count, args.steps, args.seed)


if __name__ == "__main__":
    main()
