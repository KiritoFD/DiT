"""Build verified 57,074-row v2 Clean+Prov dataset and latent shards locally on 4090."""
import csv
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path("/root/Workspace/DiT")
BASE = ROOT / "assets/flux-full"
OUT = BASE / "clean_v2_57k"
MANIFEST = OUT / "manifest_57k.csv"
SRC_LATENTS = BASE / "latents"
VAE_PATH = ROOT / "pretrained_models/sd-vae-ft-ema"
SF = 0.17382337054525954
SHIFT = 1.227033472576295
SHARD_ROWS = 4096


def assign_specialized_weights(rows: list[dict]) -> dict[tuple[str, str], float]:
    """Compute normalized per-row sample_weight targeting 12.5% Huizong/Kai + 12.5% Huaisu/Cao + 75% 7-slot replay."""
    special_targets = {
        ("宋徽宗", "楷"): 0.125,
        ("怀素", "草"): 0.125,
    }
    tier_mult_special = {"gold": 2.0, "silver": 1.2}
    tier_mult_replay = {"gold": 1.5, "silver": 1.1}

    by_slot: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        by_slot.setdefault((r["calligrapher"], r["script"]), []).append(r)

    replay_slots = {k: len(v) for k, v in by_slot.items() if k not in special_targets}
    replay_total = sum(replay_slots.values())
    slot_shares = dict(special_targets)
    for k, cnt in replay_slots.items():
        slot_shares[k] = 0.75 * (cnt / float(replay_total))

    for slot, s_rows in by_slot.items():
        mult_map = tier_mult_special if slot in special_targets else tier_mult_replay
        raw = [mult_map.get(r["v2_quality_tier"], 1.0) for r in s_rows]
        denom = sum(raw)
        share = slot_shares[slot]
        for r, w in zip(s_rows, raw):
            r["sample_weight"] = f"{share * (w / denom):.12g}"
    return slot_shares


def main():
    t0 = time.monotonic()
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 57074:
        raise ValueError(f"Expected 57074 rows, got {len(rows)}")

    changed_rows = []
    out_rows = []
    for r in rows:
        iid = int(r["img_id"])
        if r["changed_from_orig"] == "1":
            img_p = OUT / "changed_pngs" / f"{iid}.png"
        else:
            img_p = BASE / r["orig_rel_path"]
        if not img_p.is_file():
            raise FileNotFoundError(img_p)
        sha = hashlib.sha256(img_p.read_bytes()).hexdigest()
        if sha != r["target_sha256"]:
            raise ValueError(f"SHA256 mismatch at img_id={iid}: {sha} != {r['target_sha256']}")
        row_out = {
            "img_id": str(iid),
            "image_path": str(img_p),
            "calligrapher": r["calligrapher"],
            "calligrapher_id": r["calligrapher_id"],
            "script": r["script"],
            "script_id": r["script_id"],
            "character": r["character"],
            "character_id": r["character_id"],
            "slot_name": r["slot_name"],
            "source": r["source"],
            "tag": r["tag"],
            "generic": r["generic"],
            "sample_weight": r["sample_weight"],
            "v2_quality_tier": r["v2_quality_tier"],
            "v2_selected_origin": r["v2_selected_origin"],
            "effective_q_grade": r["effective_q_grade"],
            "changed_from_orig": r["changed_from_orig"],
            "target_sha256": r["target_sha256"],
        }
        out_rows.append(row_out)
        if r["changed_from_orig"] == "1":
            changed_rows.append(row_out)

    slot_shares = assign_specialized_weights(out_rows)
    w_sum = sum(float(r["sample_weight"]) for r in out_rows)
    if abs(w_sum - 1.0) > 1e-6:
        raise ValueError(f"Weights do not sum to 1.0: {w_sum}")

    fields = list(out_rows[0].keys())
    train_csv = OUT / "train.csv"
    tmp_csv = OUT / "train.csv.tmp"
    with tmp_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    os.replace(tmp_csv, train_csv)
    print(f"Verified 57,074 PNG SHA256s and wrote {train_csv} in {time.monotonic() - t0:.1f}s")

    # Load unchanged latents from existing 4090 flux-full shards
    need_reuse_ids = {int(r["img_id"]) for r in out_rows if r["changed_from_orig"] == "0"}
    reused_latents: dict[int, np.ndarray] = {}
    for sp in sorted(SRC_LATENTS.glob("shard_*.npz")):
        with np.load(sp, allow_pickle=False) as sh:
            for lat, iid in zip(sh["latents"], sh["img_ids"]):
                ii = int(iid)
                if ii in need_reuse_ids:
                    reused_latents[ii] = lat.copy()
    if len(reused_latents) != len(need_reuse_ids):
        raise ValueError(f"Reuse count mismatch: {len(reused_latents)} != {len(need_reuse_ids)}")
    print(f"Reused {len(reused_latents)} existing latents from {SRC_LATENTS}")

    # Encode changed PNGs in FP16 on 4090 GPU
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(VAE_PATH, local_files_only=True, torch_dtype=torch.float16)
    vae.to("cuda", memory_format=torch.channels_last).eval().requires_grad_(False)
    encoded_latents: dict[int, np.ndarray] = {}
    bs = 128
    with torch.inference_mode():
        for start in range(0, len(changed_rows), bs):
            batch = changed_rows[start:start + bs]
            imgs = []
            for row in batch:
                with Image.open(row["image_path"]) as im:
                    arr = np.asarray(im.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC), dtype=np.float32)
                imgs.append(arr.transpose(2, 0, 1) / 127.5 - 1.0)
            x = torch.from_numpy(np.stack(imgs)).to("cuda", dtype=torch.float16).contiguous(memory_format=torch.channels_last)
            z = ((vae.encode(x).latent_dist.mode().float() - SHIFT) * SF).half()
            if not torch.isfinite(z).all():
                raise FloatingPointError("Nonfinite encoded latent")
            for row, lat in zip(batch, z.cpu().numpy()):
                encoded_latents[int(row["img_id"])] = lat.astype(np.float16)
    print(f"Encoded {len(encoded_latents)} changed PNGs on CUDA in total elapsed {time.monotonic() - t0:.1f}s")

    # Write shards deterministically
    lat_dir = OUT / "latents"
    lat_dir.mkdir(parents=True, exist_ok=True)
    for old_sp in lat_dir.glob("shard_*.npz"):
        old_sp.unlink()

    n_shards = (len(out_rows) + SHARD_ROWS - 1) // SHARD_ROWS
    for si in range(n_shards):
        batch = out_rows[si * SHARD_ROWS:(si + 1) * SHARD_ROWS]
        lats, iids, names = [], [], []
        for r in batch:
            ii = int(r["img_id"])
            lat = encoded_latents[ii] if ii in encoded_latents else reused_latents[ii]
            lats.append(lat)
            iids.append(ii)
            names.append(Path(r["image_path"]).name)
        sp = lat_dir / f"shard_{si:05d}.npz"
        tmp_sp = sp.with_suffix(".tmp")
        with tmp_sp.open("wb") as f:
            np.savez(
                f,
                latents=np.stack(lats).astype(np.float16),
                img_ids=np.asarray(iids, dtype=np.int64),
                names=np.asarray(names),
            )
        os.replace(tmp_sp, sp)

    # Roundtrip spot check on first 32 encoded samples
    sample_lats = torch.from_numpy(np.stack([encoded_latents[int(r["img_id"])] for r in changed_rows[:32]])).cuda().float()
    with torch.inference_mode():
        dec = vae.decode((sample_lats / SF + SHIFT).half()).sample
        assert torch.isfinite(dec).all(), "Nonfinite decode spot check"

    complete = {
        "rows": len(out_rows),
        "reused": len(reused_latents),
        "encoded": len(encoded_latents),
        "shards": n_shards,
        "scaling_factor": SF,
        "shift_factor": SHIFT,
        "slot_shares": {f"{k[0]}/{k[1]}": v for k, v in sorted(slot_shares.items())},
        "slot_counts": {f"{k[0]}/{k[1]}": v for k, v in sorted(Counter((r["calligrapher"], r["script"]) for r in out_rows).items())},
        "seconds": time.monotonic() - t0,
    }
    (lat_dir / "cache_complete.json").write_text(json.dumps(complete, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(complete, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
