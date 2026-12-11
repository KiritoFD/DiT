"""Build a 50% Song-Huizong / 50% replay dataset with original-GT anchor and Qwen topology targets."""
import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path("/root/Workspace/DiT")
BASE = ROOT / "assets/flux-full"
OUT = BASE / "hz_qwen_topology_train_20261206"
SRC_CSV = BASE / "train.csv"
SRC_LATENTS = BASE / "latents"
NEW_IMAGES = BASE / "hz_qwen21_topology_full_20261206/train256"
VAE_PATH = ROOT / "pretrained_models/sd-vae-ft-ema"
SF = 0.17382337054525954
SHIFT = 1.227033472576295
NEW_ID_BASE = 900000000


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-dir", type=Path, default=NEW_IMAGES)
    parser.add_argument("--dataset-dir", type=Path, default=OUT)
    parser.add_argument("--variant", default="topology_close")
    parser.add_argument("--target-source", default="qwen21_topology_close_full")
    parser.add_argument("--new-id-base", type=int, default=NEW_ID_BASE)
    args = parser.parse_args()
    out = args.dataset_dir
    target_dir = args.target_dir
    began = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    with SRC_CSV.open(encoding="utf-8-sig", newline="") as stream:
        original = list(csv.DictReader(stream))
    hz = [row for row in original if row["calligrapher"] == "宋徽宗" and row["script"] == "楷"]
    if len(original) != 124486 or len(hz) != 1980:
        raise ValueError(f"Unexpected source sizes: all={len(original)} hz={len(hz)}")
    new_rows = []
    for row in hz:
        iid = int(row["img_id"])
        image_path = target_dir / f"{iid}_{args.variant}.png"
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        new = dict(row)
        new["img_id"] = str(args.new_id_base + iid)
        new["source_img_id"] = str(iid)
        new["image_path"] = str(image_path)
        new["source_image_path"] = row["image_path"]
        new["source"] = args.target_source
        new["tag"] = args.target_source
        new["pixel_sha256"] = hashlib.sha256(image_path.read_bytes()).hexdigest()
        mask = (cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE) < 128).astype(np.uint8)
        component_count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA]
        new["components"] = str(component_count - 1)
        new["tiny_components_lt50"] = str(int((areas < 50).sum()))
        new_rows.append(new)

    other = [row for row in original if not (row["calligrapher"] == "宋徽宗" and row["script"] == "楷")]
    other_weight_sum = sum(float(row["sample_weight"]) for row in other)
    for row in original:
        if row["calligrapher"] == "宋徽宗" and row["script"] == "楷":
            row["sample_weight"] = f"{0.25 / len(hz):.12g}"
        else:
            row["sample_weight"] = f"{0.5 * float(row['sample_weight']) / other_weight_sum:.12g}"
    for row in new_rows:
        row["sample_weight"] = f"{0.25 / len(new_rows):.12g}"
    rows = original + new_rows
    weight_sum = sum(float(row["sample_weight"]) for row in rows)
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(f"Sample weights do not sum to one: {weight_sum}")

    fields = list(dict.fromkeys(key for row in rows for key in row))
    csv_path = out / "train.csv"
    temporary_csv = out / "train.csv.tmp"
    with temporary_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_csv, csv_path)

    latent_dir = out / "latents"
    latent_dir.mkdir(exist_ok=True)
    for shard in sorted(SRC_LATENTS.glob("shard_*.npz")):
        destination = latent_dir / shard.name
        if not destination.exists():
            destination.symlink_to(shard)

    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(VAE_PATH, local_files_only=True, torch_dtype=torch.float16)
    vae.to("cuda", memory_format=torch.channels_last).eval().requires_grad_(False)
    encoded = []
    batch_size = 128
    with torch.inference_mode():
        for start in range(0, len(new_rows), batch_size):
            batch = new_rows[start:start + batch_size]
            images = []
            for row in batch:
                with Image.open(row["image_path"]) as image:
                    array = np.asarray(image.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC), dtype=np.float32)
                images.append(array.transpose(2, 0, 1) / 127.5 - 1.0)
            x = torch.from_numpy(np.stack(images)).to("cuda", dtype=torch.float16).contiguous(memory_format=torch.channels_last)
            z = ((vae.encode(x).latent_dist.mode().float() - SHIFT) * SF).half()
            if not torch.isfinite(z).all():
                raise FloatingPointError("Nonfinite encoded latent")
            encoded.extend(lat.numpy() for lat in z.cpu())
            print(f"encoded {min(start + batch_size, len(new_rows))}/{len(new_rows)}", flush=True)
    shard_path = latent_dir / "shard_09999.npz"
    temporary_shard = shard_path.with_suffix(".tmp")
    with temporary_shard.open("wb") as stream:
        np.savez(
            stream,
            latents=np.stack(encoded).astype(np.float16),
            img_ids=np.asarray([int(row["img_id"]) for row in new_rows], dtype=np.int64),
            names=np.asarray([Path(row["image_path"]).name for row in new_rows]),
        )
    os.replace(temporary_shard, shard_path)
    sample_latents = torch.from_numpy(np.stack(encoded[:32])).cuda().float()
    with torch.inference_mode():
        decoded = vae.decode((sample_latents / SF + SHIFT).half()).sample
    if not torch.isfinite(decoded).all():
        raise FloatingPointError("Nonfinite decode spot check")
    save_json(out / "cache_complete.json", {
        "rows": len(rows),
        "reused": len(original),
        "encoded": len(new_rows),
        "shards": len(list(latent_dir.glob("shard_*.npz"))),
        "song_huizong_share": 0.50,
        "song_huizong_original_anchor_share": 0.25,
        "song_huizong_qwen_target_share": 0.25,
        "other_slots_replay_share": 0.50,
        "new_id_base": args.new_id_base,
        "target_dir": str(target_dir),
        "target_variant": args.variant,
        "scaling_factor": SF,
        "shift_factor": SHIFT,
        "seconds": time.monotonic() - began,
    })
    print(json.dumps(json.loads((out / "cache_complete.json").read_text()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
