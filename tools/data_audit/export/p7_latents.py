#!/usr/bin/env python3
"""Build and validate a versioned Gold/Silver latent subset on the RTX3090.

Run GPU commands under: flock -n assets/flux-full/pipeline.lock ...
The original flux-full cache is read-only; incomplete shards use atomic publication.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from tools.data_audit.export.common import IDENTITY_FIELDS, SF, SHIFT, encode_rows, load_cache, read_rows

ROOT = Path("/root/Workspace/DiT")
AUDIT = ROOT / "data_audit"
SOURCE_CSV = ROOT / "assets/flux-full/train.csv"
SOURCE_CACHE = ROOT / "assets/flux-full/latents"
MANIFEST = AUDIT / "manifests/clean.csv"
P7_MANIFEST = AUDIT / "manifests/p7_clean.csv"
OUTPUT = AUDIT / "latents/v1"
VAE_PATH = ROOT / "pretrained_models/sd-vae-ft-ema"


def read_source():
    rows = read_rows(SOURCE_CSV)
    return {int(row["img_id"]): row for row in rows}


def validate_manifest(rows, source):
    for row in rows:
        img_id = int(row["img_id"])
        assert row["quality_tier"] in {"Gold", "Silver"}, (img_id, row["quality_tier"])
        assert row["eval200_id_overlap"] == "0", (img_id, "eval200 leakage")
        assert row["source_group_id"]
        original = source[img_id]
        for key in IDENTITY_FIELDS:
            assert row[key] == original[key], (img_id, key, row[key], original[key])
        image = Path(row["image_path"])
        if not image.is_absolute():
            image = ROOT / image
        assert image.is_file(), (img_id, image)
        restored = row["repair_history"].startswith("restored_from_raw")
        if restored:
            assert image.name == f"{img_id}.png" and image.parent.name == "cleaned_images", (img_id, image)
        else:
            assert image.resolve() == Path(original["image_path"]).resolve(), (img_id, "untracked image change", image)


def export(args):
    import torch
    from diffusers import AutoencoderKL

    assert torch.cuda.is_available(), "P7 latent export requires CUDA"
    begun = time.monotonic()
    rows = read_rows(P7_MANIFEST)
    source = read_source()
    validate_manifest(rows, source)
    old = load_cache(SOURCE_CACHE)
    ids = [int(row["img_id"]) for row in rows]
    assert set(ids) <= set(source) & set(old), "Manifest IDs missing from source CSV/cache"
    assert all(int(row["eval200_near_duplicate_candidate"]) == 0 for row in rows)
    restored = [row for row in rows if row["repair_history"].startswith("restored_from_raw")]
    torch.set_num_threads(1)
    for row in rows:
        img_id = int(row["img_id"])
        assert old[img_id][1] == Path(source[img_id]["image_path"]).name
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plan_path = OUTPUT / "plan.json"
    plan = {"manifest_path": str(P7_MANIFEST), "manifest_size_bytes": P7_MANIFEST.stat().st_size,
            "rows": len(rows), "restored_rows": len(restored), "scaling_factor": SF,
            "shift_factor": SHIFT, "source_cache_path": str(SOURCE_CACHE),
            "source_cache_size_bytes": sum(p.stat().st_size for p in SOURCE_CACHE.glob("shard_*.npz")),
            "vae_path": str(VAE_PATH)}
    if plan_path.exists():
        assert json.loads(plan_path.read_text(encoding="utf-8")) == plan, "Frozen P7 plan changed"
    else:
        plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    frozen_manifest = OUTPUT / "manifest.csv"
    manifest_bytes = P7_MANIFEST.read_bytes()
    if frozen_manifest.exists():
        assert frozen_manifest.read_bytes() == manifest_bytes, "P7 manifest changed after export began"
    else:
        frozen_manifest.write_bytes(manifest_bytes)

    total_shards = (len(rows) + args.shard_rows - 1) // args.shard_rows
    vae = AutoencoderKL.from_pretrained(VAE_PATH, torch_dtype=torch.float16)
    vae = vae.to(device="cuda", memory_format=torch.channels_last).eval()
    vae.requires_grad_(False)
    dirty_rows = [row for row in rows if row["repair_history"].startswith("restored_from_raw")]
    encoded = encode_rows(vae, dirty_rows, ROOT, args.batch_size)
    encoded_by_id = {int(row["img_id"]): latent for row, latent in zip(dirty_rows, encoded)}
    with torch.inference_mode():
        for shard_idx in range(total_shards):
            start = shard_idx * args.shard_rows
            batch = rows[start:start + args.shard_rows]
            path = OUTPUT / f"shard_{shard_idx:05d}.npz"
            shard_ids = np.asarray([int(row["img_id"]) for row in batch], dtype=np.int64)
            names = np.asarray([Path(source[int(row["img_id"])]["image_path"]).name for row in batch])
            result = np.stack([encoded_by_id[int(row["img_id"])] if int(row["img_id"]) in encoded_by_id else old[int(row["img_id"])][0] for row in batch])
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    assert np.array_equal(saved["img_ids"], shard_ids)
                    assert np.array_equal(saved["names"], names)
                    assert saved["latents"].shape == (len(batch), 4, 32, 32)
                    assert saved["latents"].dtype == np.float16 and np.isfinite(saved["latents"]).all()
                    assert np.array_equal(saved["latents"], result), f"Resume latent mismatch in {path.name}"
                continue
            assert np.isfinite(result).all()
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez(stream, latents=result, img_ids=shard_ids, names=names)
            os.replace(temporary, path)
            print(f"published {path.name}: {len(batch)} rows", flush=True)

    index = []
    for path in sorted(OUTPUT.glob("shard_*.npz")):
        with np.load(path, allow_pickle=False) as shard:
            shard_ids = shard["img_ids"]
            index.append({"path": str(path), "size_bytes": path.stat().st_size,
                          "rows": len(shard_ids), "first_img_id": int(shard_ids[0]),
                          "last_img_id": int(shard_ids[-1])})
    assert len(index) == total_shards
    (OUTPUT / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    verify_cpu(rows, old)
    summary = {**plan, "shards": total_shards, "encoded_restored_rows": len(restored),
               "reused_original_rows": len(rows) - len(restored),
               "seconds": round(time.monotonic() - begun, 2), "complete": True,
               "accelerated_by": "RTX 3090 CUDA FP16 VAE encode for restored images; original latents reused by img_id"}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def output_latents():
    for path in sorted(OUTPUT.glob("shard_*.npz")):
        with np.load(path, allow_pickle=False) as shard:
            yield shard["latents"].copy(), shard["img_ids"].copy(), shard["names"].copy()


def verify_cpu(rows=None, old=None):
    rows = rows or read_rows(P7_MANIFEST)
    old = old or load_cache(SOURCE_CACHE)
    expected = [int(row["img_id"]) for row in rows]
    got, names = [], []
    unchanged = {int(row["img_id"]): old[int(row["img_id"])][0] for row in rows
                 if not row["repair_history"].startswith("restored_from_raw")}
    shard_paths = sorted(OUTPUT.glob("shard_*.npz"))
    assert shard_paths, f"No output shards in {OUTPUT}"
    for z, ids, shard_names in output_latents():
        assert z.shape == (len(ids), 4, 32, 32) and z.dtype == np.float16
        assert len(ids) == len(shard_names) and np.isfinite(z).all()
        for latent, img_id in zip(z, ids):
            img_id = int(img_id)
            if img_id in unchanged:
                assert np.array_equal(latent, unchanged.pop(img_id)), f"Reused latent changed for {img_id}"
        got.extend(int(i) for i in ids)
        names.extend(str(n) for n in shard_names)
    assert got == expected, "Output shard row order/coverage differs from frozen manifest"
    assert len(got) == len(set(got))
    assert not unchanged, "Missing rows expected to reuse the source cache"
    source_names = [old[i][1] for i in expected]
    assert names == source_names, "Cached source name identity mismatch"
    index = json.loads((OUTPUT / "index.json").read_text(encoding="utf-8"))
    assert [entry["path"] for entry in index] == [str(path) for path in shard_paths]
    assert sum(entry["rows"] for entry in index) == len(expected)
    return True


def verify_gpu(args):
    import torch
    from diffusers import AutoencoderKL
    assert torch.cuda.is_available(), "P7 GPU verification requires CUDA"
    rows = read_rows(P7_MANIFEST)
    old = load_cache(SOURCE_CACHE)
    verify_cpu(rows, old)
    restored = [row for row in rows if row["repair_history"].startswith("restored_from_raw")]
    selected = [row for row in restored if int(row["eval200_near_duplicate_candidate"]) == 0][:args.sample]
    assert selected
    vae = AutoencoderKL.from_pretrained(VAE_PATH, torch_dtype=torch.float16)
    vae = vae.to(device="cuda", memory_format=torch.channels_last).eval()
    vae.requires_grad_(False)
    verify_batch_size = 64
    torch.set_num_threads(1)
    encoded = encode_rows(vae, selected, ROOT, verify_batch_size)
    wanted = {int(row["img_id"]): i for i, row in enumerate(selected)}
    for z, ids, _ in output_latents():
        for latent, img_id in zip(z, ids):
            i = wanted.pop(int(img_id), None)
            if i is not None:
                assert np.allclose(latent, encoded[i], atol=1e-3, rtol=1e-3)
    assert not wanted, f"Missing restored latent identities: {sorted(wanted)}"
    with torch.inference_mode():
        z = torch.from_numpy(encoded).to("cuda", dtype=torch.float16)
        decoded = vae.decode(z / SF + SHIFT).sample
    assert torch.isfinite(decoded).all()
    assert decoded.shape == (len(selected), 3, 256, 256)
    result = {"gpu_reencode_identity_rows": len(selected), "verify_batch_size": verify_batch_size,
              "decode_shape": list(decoded.shape), "decode_finite": True,
              "manifest_rows": len(rows), "manifest_path": str(P7_MANIFEST)}
    (OUTPUT / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export")
    exp.add_argument("--batch-size", type=int, default=64)
    exp.add_argument("--shard-rows", type=int, default=4096)
    check = sub.add_parser("verify")
    check.add_argument("--gpu", action="store_true")
    check.add_argument("--sample", type=int, default=16)
    check.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.command == "export":
        assert args.batch_size > 0 and args.shard_rows > 0
        export(args)
    elif args.gpu:
        verify_gpu(args)
    else:
        verify_cpu()
        print("P7 CPU identity, shape, finiteness and coverage checks passed")


if __name__ == "__main__":
    main()
