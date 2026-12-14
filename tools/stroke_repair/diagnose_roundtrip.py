"""Recheck pred50k VAE round-trip with the corrected non-transposing decoder."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.stroke_repair.diagnose import compare, decode, encode, load_gray, load_vae, read_rows, select_panel
from src.unet.io import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/serve_incoming/runs/clean7_pair/S4/checkpoints/0050000.pt")
    parser.add_argument("--output", default="runs/stroke_repair/diagnostics_fixed")
    parser.add_argument("--microbatch", type=int, default=2)
    args = parser.parse_args()
    if args.microbatch < 1:
        raise ValueError("microbatch must be positive")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Corrected VAE round-trip requires CUDA")
    _, cfg, checkpoint = load(args.checkpoint, "cuda", use_ema=True)
    del checkpoint
    rows = select_panel(read_rows(cfg.data_csv), Path(cfg.std_soft_root), "宋徽宗_楷")
    gt = load_gray(rows)
    vae = load_vae(cfg.vae_path)
    reconstruction = decode(vae, encode(vae, gt, cfg, args.microbatch), cfg, args.microbatch)
    records = [dict(index=i, character=row["character"], slot=row["slot_name"], img_id=row["img_id"],
                    **compare(gt[i], reconstruction[i])) for i, row in enumerate(rows)]
    report = {key: float(np.mean([row[key] for row in records])) for key in records[0]
              if key not in ("index", "character", "slot", "img_id")}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "roundtrip.npz", gt=gt, reconstruction=reconstruction)
    (output / "roundtrip.json").write_text(json.dumps(dict(checkpoint=args.checkpoint, samples=records,
                                                              mean=report), ensure_ascii=False, indent=2))
    tile, font = 160, ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 16)
    sheet = Image.new("RGB", (tile * 3, 22 + len(rows) * (tile + 20)), "#eef1f3")
    draw = ImageDraw.Draw(sheet)
    for col, name in enumerate(("GT", "VAE round-trip", "absolute diff ×3")):
        draw.text((col * tile + 4, 2), name, font=font, fill="#172f46")
    for i, row in enumerate(rows):
        y = 22 + i * (tile + 20)
        draw.text((4, y + 4), f"{row['character']} {row['slot_name']}", font=font, fill="#172f46")
        diff = np.abs(gt[i].astype(np.int16) - reconstruction[i].astype(np.int16)).clip(0, 255).astype(np.uint8)
        for col, image in enumerate((gt[i], reconstruction[i], 255 - diff * 3)):
            sheet.paste(Image.fromarray(image).resize((tile, tile)), (col * tile, y))
    sheet.save(output / "roundtrip.png")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
