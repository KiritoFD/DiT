"""Gather verified v2 latents by ID, encoding only changed kept images."""

import csv
import json
import numpy as np
import torch
from diffusers import AutoencoderKL
from ..cache import ROOT, VAE, SCALE, SHIFT, load_binary

OUT = ROOT.with_name("denoised_v1")


@torch.inference_mode()
def main():
    quality = {r["img_id"]: r for r in csv.DictReader((OUT / "quality.csv").open()) if r["status"] == "keep"}
    rows = list(csv.DictReader((OUT / "train.csv").open()))
    by_id = {int(r["img_id"]): r for r in rows}
    assert len(rows) == len(by_id) == 104779
    old = json.loads((ROOT / "cache_complete.json").read_text())
    assert (old["vae_path"], old["scaling_factor"], old["shift_factor"]) == (str(VAE), SCALE, SHIFT)
    original = list(csv.DictReader((ROOT / "train.csv").open()))
    assert len(original) == old["encoded"] == 124486
    dest = OUT / "latents"
    dest.mkdir()
    model = AutoencoderKL.from_pretrained(VAE, torch_dtype=torch.float16, local_files_only=True)
    model.eval().requires_grad_(False).to("cuda", memory_format=torch.channels_last)
    shards = []
    cursor = 0
    offset = 0
    for index, info in enumerate(old["shards"]):
        part = original[offset : offset + info["rows"]]
        offset += len(part)
        with np.load(info["path"], allow_pickle=False) as data:
            ids = data["img_ids"]
            names = data["names"]
            np.testing.assert_array_equal(ids, [int(r["img_id"]) for r in part])
            np.testing.assert_array_equal(names, [r["img_id"] + ".png" for r in part])
            idx = [j for j, k in enumerate(ids) if k in by_id]
            z = data["latents"][idx]
        np.testing.assert_array_equal(ids[idx], [int(r["img_id"]) for r in rows[cursor : cursor + len(idx)]])
        cursor += len(idx)
        changed = []
        for pos, j in enumerate(idx):
            row = by_id[ids[j]]
            assert row["image_path"] == str(OUT / "images" / f"{(offset - len(part) + j) // 1000:03d}" / names[j])
            if float(quality[row["img_id"]]["iou"]) < 1:
                changed.append(pos)
        for start in range(0, len(changed), 8):
            batch = changed[start : start + 8]
            pixels = np.stack([load_binary(by_id[ids[idx[j]]]["image_path"]) for j in batch])
            x = torch.from_numpy(pixels).to("cuda", dtype=torch.float16).div_(127.5).sub_(1)
            x = x[:, None].expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
            latent = model.encode(x).latent_dist.mode()
            z[batch] = ((latent.float() - SHIFT) * SCALE).half().cpu().numpy()
        assert np.isfinite(z).all()
        path = dest / f"shard_{index:05d}.npz"
        np.savez(path, latents=z, img_ids=ids[idx], names=names[idx])
        with np.load(path, allow_pickle=False) as check:
            for key, values in [("latents", z), ("names", names[idx]), ("img_ids", ids[idx])]:
                np.testing.assert_array_equal(check[key], values)
        shards.append(dict(path=str(path), size=path.stat().st_size, rows=len(idx), fresh=len(changed)))
        print(cursor, len(changed), flush=True)
    assert cursor == len(rows) and offset == len(original)
    csv_path = OUT / "train.csv"
    report = dict(
        rows=cursor,
        encoded=cursor,
        shards=shards,
        vae_path=str(VAE),
        scaling_factor=SCALE,
        shift_factor=SHIFT,
        train_csv=dict(path=str(csv_path), size=csv_path.stat().st_size),
    )
    (OUT / "cache_complete.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
