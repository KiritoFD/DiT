"""Generate paired CFG1/1.5/2 panels using identical noise and conditions."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.unet.io import load
from src.utils.std_soft_glyph import StdSoftGlyphStore
from tools.stroke_repair.diagnose import decode, encode, load_vae, sample
from tools.stroke_repair.evaluate import read_rows, select_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/serve_incoming/runs/clean7_pair/S4/checkpoints/0050000.pt")
    parser.add_argument("--data", default="assets/clean7/train.csv")
    parser.add_argument("--std", default="assets/clean7/std_bbox64")
    parser.add_argument("--output", default="runs/stroke_repair/cfg_pairs")
    parser.add_argument("--characters", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29])
    parser.add_argument("--microbatch", type=int, default=2)
    args = parser.parse_args()
    if args.characters != 200 or args.seeds != [11, 29]:
        raise ValueError("Use the registered 200-character, seeds [11, 29] evaluation contract")
    torch.set_num_threads(8)
    if not torch.cuda.is_available():
        raise RuntimeError("CFG paired generation requires CUDA")
    model, cfg, checkpoint = load(args.checkpoint, "cuda", use_ema=True)
    if checkpoint["train_steps"] != 50000:
        raise ValueError("Teacher must be pred50k EMA")
    model.eval().requires_grad_(False).to(memory_format=torch.channels_last)
    rows = select_rows(read_rows(args.data), args.characters, "宋徽宗_楷")
    expanded = [row for _ in args.seeds for row in rows]
    generator = torch.Generator(device="cuda").manual_seed(20261214)
    noise = torch.randn(len(expanded), 4, 32, 32, device="cuda", generator=generator).cpu().numpy()
    bank = StdSoftGlyphStore(args.std, preload=False)
    vae = load_vae(cfg.vae_path)
    gt = np.stack([np.asarray(Image.open(row["image_path"]).convert("L"), dtype=np.uint8)
                   for row in expanded])
    outputs = {}
    for scale in (1.0, 1.5, 2.0):
        started = time.monotonic()
        latent = sample(model, cfg, bank, expanded, noise, 50, scale, args.microbatch)
        outputs[f"cfg{scale:g}"] = decode(vae, latent, cfg, args.microbatch)
        print(f"CFG {scale:g} complete in {(time.monotonic() - started) / 60:.1f} min", flush=True)
    started = time.monotonic()
    outputs["vae_roundtrip"] = decode(vae, encode(vae, gt, cfg, args.microbatch), cfg, args.microbatch)
    print(f"VAE round-trip complete in {(time.monotonic() - started) / 60:.1f} min", flush=True)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "images.npz", gt=gt, **outputs)
    with (output / "selection.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("seed", "index", "character", "img_id", "slot_name", "image_path"))
        writer.writeheader()
        for seed_index, seed in enumerate(args.seeds):
            for index, row in enumerate(rows):
                writer.writerow(dict(seed=seed, index=index, **{k: row[k] for k in ("character", "img_id", "slot_name", "image_path")}))
    (output / "contract.json").write_text(json.dumps(dict(checkpoint=args.checkpoint, train_steps=50000,
                                                             characters=args.characters, seeds=args.seeds,
                                                             scales=[1.0, 1.5, 2.0], heun_steps=50,
                                                             noise_seed=20261214), ensure_ascii=False, indent=2))
    print(json.dumps(dict(output=str(output), generated=len(expanded)), ensure_ascii=False))


if __name__ == "__main__":
    main()
