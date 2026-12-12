"""Encode the original binary crops for the S4 latent-STD trainer."""
import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image

ROOT = Path("runs/pred_bias_1212/raw_binary_v2").resolve()
FIRST = ROOT.with_name("raw_binary")
VAE = Path("pretrained_models/sd-vae-ft-ema").resolve()
SCALE, SHIFT = 0.17382337054525954, 1.227033472576295
BATCH, SHARD = 128, 16384


def load_binary(path):
    with Image.open(path) as image:
        if image.format != "PNG" or image.size != (256, 256) or image.mode != "L":
            raise ValueError(f"Expected a 256×256 binary PNG at {path}")
        gray = np.asarray(image)
    if not ((gray == 0) | (gray == 255)).all() or gray.min() == gray.max():
        raise ValueError(f"Expected both black and white pixels only in {path}")
    return gray


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-first-pass", action="store_true")
    parser.add_argument("--clean7", action="store_true")
    args = parser.parse_args()
    reuse = args.reuse_first_pass
    root = Path("assets/clean7").resolve() if args.clean7 else ROOT
    expected_rows = 102508 if args.clean7 else 124486
    assert not (args.clean7 and reuse)
    if reuse:
        old = json.loads((FIRST / "cache_complete.json").read_text())
        assert (old["vae_path"], old["scaling_factor"], old["shift_factor"]) == (str(VAE), SCALE, SHIFT)
        assert old["encoded"] == old["rows"] == 124486
    start = time.monotonic()
    csv_path = root / "train.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [(int(r["img_id"]), Path(r["image_path"])) for r in csv.DictReader(stream)]
    if len(rows) != expected_rows:
        raise ValueError(f"Expected all {expected_rows} scans, found {len(rows)}")
    if len({i for i, _ in rows}) != len(rows) or len({p for _, p in rows}) != len(rows):
        raise ValueError("Repeated img_id or image_path in train.csv")
    if not all(p == root / "images" / f"{k//1000:03d}" / f"{i}.png" for k, (i, p) in enumerate(rows)):
        raise ValueError("Training paths do not match the raw binary export")

    output = root / "latents"
    output.mkdir(exist_ok=True)
    marker = root / "cache_complete.json"
    if marker.exists() or any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite cache in {root}")
    vae = AutoencoderKL.from_pretrained(VAE, torch_dtype=torch.float16, local_files_only=True)
    vae.eval().requires_grad_(False).to("cuda", memory_format=torch.channels_last)
    shards = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for index, first in enumerate(range(0, len(rows), SHARD)):
            part = rows[first:first + SHARD]
            ids = np.array([i for i, _ in part], dtype=np.int64)
            names = np.array([p.name for _, p in part])
            path = output / f"shard_{index:05d}.npz"
            latents = np.empty((len(part), 4, 32, 32), dtype=np.float16)
            changed = np.arange(len(part))
            if reuse:
                with np.load(FIRST / "latents" / path.name, allow_pickle=False) as previous:
                    np.testing.assert_array_equal(previous["img_ids"], ids)
                    np.testing.assert_array_equal(previous["names"], names)
                    latents[:] = previous["latents"]
                changed = np.array([j for j, (_, p) in enumerate(part)
                                    if p.read_bytes() != (FIRST / p.relative_to(root)).read_bytes()], dtype=int)
            buffer = torch.empty((len(changed), 4, 32, 32), device="cuda", dtype=torch.float16)
            for begin in range(0, len(changed), BATCH):
                batch = changed[begin:begin + BATCH]
                pixels = np.stack(list(pool.map(load_binary, (part[j][1] for j in batch))))
                x = torch.from_numpy(pixels).to("cuda", dtype=torch.float16, non_blocking=True)
                x = x.div_(127.5).sub_(1)[:, None].expand(-1, 3, -1, -1)
                z = vae.encode(x.contiguous(memory_format=torch.channels_last)).latent_dist.mode()
                buffer[begin:begin + len(batch)] = (z.float() - SHIFT) * SCALE

            # The S4 loader globs shard_*.npz only at the top level.
            latents[changed] = buffer.cpu().numpy()
            if not np.isfinite(latents).all():
                raise FloatingPointError(f"Non-finite latent in shard {index}")
            with path.open("xb") as stream:
                np.savez(stream, latents=latents, img_ids=ids, names=names)
            with np.load(path, allow_pickle=False) as saved:
                for key, expected in (("img_ids", ids), ("names", names), ("latents", latents)):
                    if not np.array_equal(saved[key], expected):
                        raise ValueError(f"Read-back mismatch for {key} in {path}")
            shards.append(dict(path=str(path), size=path.stat().st_size, rows=len(part), fresh=len(changed)))
            print(f"verified {path.name} after {time.monotonic() - start:.1f}s", flush=True)

    report = dict(rows=len(rows), encoded=sum(s["rows"] for s in shards),
                  train_csv=dict(path=str(csv_path), size=csv_path.stat().st_size),
                  vae_path=str(VAE), scaling_factor=SCALE, shift_factor=SHIFT,
                  shards=shards, seconds=time.monotonic() - start,
                  peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30)
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(marker)
    print("CACHE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
