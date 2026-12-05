#!/usr/bin/env python3
"""Export and verify the frozen v2 Gold/Silver manifest on the RTX 3090."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/Workspace/DiT")
from tools.data_audit.export.common import IDENTITY_FIELDS, SF, SHIFT, encode_rows, load_cache, read_rows

ROOT = Path("/root/Workspace/DiT")
AUDIT = ROOT / "data_audit"
SOURCE_CSV = ROOT / "assets/flux-full/train.csv"
SOURCE_CACHE = ROOT / "assets/flux-full/latents"
MANIFEST = AUDIT / "manifests_v2/clean.csv"
OUTPUT = AUDIT / "latents/v2"
VAE_PATH = ROOT / "pretrained_models/sd-vae-ft-ema"
FINAL_IS_KLEIN = AUDIT / "deep_clean_v2/g1a_duguang_audit.npz"


def read_source():
    return {int(row["img_id"]): row for row in read_rows(SOURCE_CSV)}


def final_is_klein():
    z = np.load(FINAL_IS_KLEIN, allow_pickle=False)
    return {int(img_id): int(flag) for img_id, flag in zip(z["img_id"], z["final_is_klein"])}


def needs_encode(row, klein_flags):
    return row["v2_selected_origin"] == "restoration_v2" or klein_flags[int(row["img_id"])] == 0


def validate_manifest(rows, source, klein_flags):
    for row in rows:
        img_id = int(row["img_id"])
        assert row["v2_quality_tier"] in {"Gold", "Silver"}, (img_id, row["v2_quality_tier"])
        assert row["v2_selected_origin"] in {"final_v1", "restoration_v2"}, (img_id, row["v2_selected_origin"])
        assert row["eval200_id_overlap"] == "0", (img_id, "eval200 leakage")
        assert "EVAL200_NEAR_DUPLICATE_HOLDOUT" not in row["v2_quality_flags"], (img_id, "eval holdout")
        assert row["source_group_id"]
        original = source[img_id]
        for key in IDENTITY_FIELDS:
            assert row[key] == original[key], (img_id, key, row[key], original[key])
        image = Path(row["image_path"])
        if not image.is_absolute():
            image = ROOT / image
        assert image.is_file(), (img_id, image)
        assert image.name == f"{img_id}.png" and image.parent.name == "cleaned_images_v2", (img_id, image)
        assert Path(row["selected_source_path"]).is_file(), (img_id, row["selected_source_path"])


def export(args):
    import torch
    from diffusers import AutoencoderKL

    assert torch.cuda.is_available(), "P7 v2 latent export requires CUDA"
    begun = time.monotonic()
    rows = read_rows(MANIFEST)
    source = read_source()
    klein_flags = final_is_klein()
    validate_manifest(rows, source, klein_flags)
    old = load_cache(SOURCE_CACHE)
    ids = [int(row["img_id"]) for row in rows]
    assert set(ids) <= set(source) & set(old), "Manifest IDs missing from source CSV/cache"
    dirty_rows = [row for row in rows if needs_encode(row, klein_flags)]
    clean_rows = [row for row in rows if not needs_encode(row, klein_flags)]
    torch.set_num_threads(1)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    plan = {
        "manifest_path": str(MANIFEST), "manifest_size_bytes": MANIFEST.stat().st_size,
        "rows": len(rows), "encoded_rows": len(dirty_rows), "reused_original_rows": len(clean_rows),
        "scaling_factor": SF, "shift_factor": SHIFT, "source_cache_path": str(SOURCE_CACHE),
        "source_cache_size_bytes": sum(p.stat().st_size for p in SOURCE_CACHE.glob("shard_*.npz")),
        "vae_path": str(VAE_PATH), "selection_policy": "v2 Gold/Silver only; restoration_v2 or changed v1 final re-encoded",
    }
    plan_path = OUTPUT / "plan.json"
    if plan_path.exists():
        assert json.loads(plan_path.read_text(encoding="utf-8")) == plan, "Frozen v2 plan changed"
    else:
        plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    frozen_manifest = OUTPUT / "manifest.csv"
    manifest_bytes = MANIFEST.read_bytes()
    if frozen_manifest.exists():
        assert frozen_manifest.read_bytes() == manifest_bytes, "V2 manifest changed after export began"
    else:
        frozen_manifest.write_bytes(manifest_bytes)

    vae = AutoencoderKL.from_pretrained(VAE_PATH, torch_dtype=torch.float16)
    vae = vae.to(device="cuda", memory_format=torch.channels_last).eval()
    vae.requires_grad_(False)
    encoded = encode_rows(vae, dirty_rows, ROOT, args.batch_size)
    encoded_by_id = {int(row["img_id"]): latent for row, latent in zip(dirty_rows, encoded)}

    total_shards = (len(rows) + args.shard_rows - 1) // args.shard_rows
    with torch.inference_mode():
        for shard_idx in range(total_shards):
            start = shard_idx * args.shard_rows
            batch = rows[start:start + args.shard_rows]
            path = OUTPUT / f"shard_{shard_idx:05d}.npz"
            shard_ids = np.asarray([int(row["img_id"]) for row in batch], dtype=np.int64)
            names = np.asarray([Path(source[int(row["img_id"])]["image_path"]).name for row in batch])
            result = np.stack([
                encoded_by_id[int(row["img_id"])] if int(row["img_id"]) in encoded_by_id else old[int(row["img_id"])][0]
                for row in batch
            ])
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
            index.append({
                "path": str(path), "size_bytes": path.stat().st_size, "rows": len(shard_ids),
                "first_img_id": int(shard_ids[0]), "last_img_id": int(shard_ids[-1]),
            })
    assert len(index) == total_shards
    (OUTPUT / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    verify_cpu(rows, old, klein_flags)
    summary = {
        **plan, "shards": total_shards, "seconds": round(time.monotonic() - begun, 2), "complete": True,
        "accelerated_by": "RTX 3090 CUDA FP16 VAE encode for changed/restored images; unchanged original latents reused by img_id",
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def output_latents():
    for path in sorted(OUTPUT.glob("shard_*.npz")):
        with np.load(path, allow_pickle=False) as shard:
            yield shard["latents"].copy(), shard["img_ids"].copy(), shard["names"].copy()


def verify_cpu(rows=None, old=None, klein_flags=None):
    rows = rows or read_rows(MANIFEST)
    old = old or load_cache(SOURCE_CACHE)
    klein_flags = klein_flags or final_is_klein()
    expected = [int(row["img_id"]) for row in rows]
    unchanged = {int(row["img_id"]): old[int(row["img_id"])][0] for row in rows if not needs_encode(row, klein_flags)}
    got, names = [], []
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
    assert names == [old[i][1] for i in expected], "Cached source name identity mismatch"
    index = json.loads((OUTPUT / "index.json").read_text(encoding="utf-8"))
    assert [entry["path"] for entry in index] == [str(path) for path in shard_paths]
    assert sum(entry["rows"] for entry in index) == len(expected)
    return True


def verify_gpu(args):
    import torch
    from diffusers import AutoencoderKL

    assert torch.cuda.is_available(), "P7 v2 GPU verification requires CUDA"
    rows = read_rows(MANIFEST)
    old = load_cache(SOURCE_CACHE)
    klein_flags = final_is_klein()
    verify_cpu(rows, old, klein_flags)
    dirty = [row for row in rows if needs_encode(row, klein_flags)]
    selected = dirty[:args.sample]
    if not selected:
        result = {"gpu_reencode_identity_rows": 0, "skipped": "no changed images in clean manifest"}
        (OUTPUT / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return

    vae = AutoencoderKL.from_pretrained(VAE_PATH, torch_dtype=torch.float16)
    vae = vae.to(device="cuda", memory_format=torch.channels_last).eval()
    vae.requires_grad_(False)
    torch.set_num_threads(1)
    encoded = encode_rows(vae, selected, ROOT, args.batch_size)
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
    result = {
        "gpu_reencode_identity_rows": len(selected), "verify_batch_size": args.batch_size,
        "decode_shape": list(decoded.shape), "decode_finite": True,
        "manifest_rows": len(rows), "manifest_path": str(MANIFEST),
    }
    (OUTPUT / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export")
    exp.add_argument("--batch-size", type=int, default=64)
    exp.add_argument("--shard-rows", type=int, default=4096)
    check = sub.add_parser("verify")
    check.add_argument("--gpu", action="store_true")
    check.add_argument("--sample", type=int, default=64)
    check.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.command == "export":
        assert args.batch_size > 0 and args.shard_rows > 0
        export(args)
    elif args.gpu:
        verify_gpu(args)
    else:
        verify_cpu()
        print("P7 v2 CPU identity, shape, finiteness and coverage checks passed")


if __name__ == "__main__":
    main()
