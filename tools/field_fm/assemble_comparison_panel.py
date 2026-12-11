"""Assemble a polarity-correct F0/F1/pair110 panel from saved artifacts (CPU only)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _gray01(array: np.ndarray) -> Image.Image:
    array = np.asarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError("comparison image contains nonfinite values")
    return Image.fromarray(np.clip(array * 255, 0, 255).astype(np.uint8)).convert("RGB")


def assemble(identities: Path, fields_dir: Path, pair_manifest: Path,
             output_dir: Path, *, f0_step: int, f1_step: int,
             pair_step: int, base_seed: int = 9012) -> dict:
    rows = json.loads(identities.read_text(encoding="utf-8"))
    pair_rows = json.loads(pair_manifest.read_text(encoding="utf-8"))
    pairs = {int(row["row_id"]): row for row in pair_rows}
    expected = [(int(row["row_id"]), base_seed + i) for i, row in enumerate(rows)]
    found = [(int(row["row_id"]), int(pairs[int(row["row_id"])]["seed"])) for i, row in enumerate(rows)]
    if expected != found:
        raise ValueError(f"row/seed identity mismatch: {expected} != {found}")
    if len(rows) != 12:
        raise ValueError(f"expected 12 fixed identities, got {len(rows)}")

    columns, cell_w, cell_h = 4, 4 * 132, 164
    panel = Image.new("RGB", (columns * cell_w, 3 * cell_h), (245, 241, 233))
    draw = ImageDraw.Draw(panel)
    records = []
    for index, row in enumerate(rows):
        row_id = int(row["row_id"])
        seed = base_seed + index
        artifacts = np.load(fields_dir / f"row_{row_id}_fields.npz")
        f0_ink = np.clip(artifacts["f0_I"], 0, 1)
        f1_ink = np.clip(artifacts["f1"][0], 0, 1)
        if int(artifacts["row_id"]) != row_id or int(artifacts["seed"]) != seed:
            raise ValueError(f"field identity mismatch for row {row_id}")
        pair = pairs[row_id]
        with Image.open(pair["output"]) as image:
            pair_gray = np.asarray(image.convert("L").resize((128, 128), Image.Resampling.LANCZOS),
                                   dtype=np.float32) / 255
        with Image.open(row["image_path"]) as image:
            gt = np.asarray(image.convert("L").resize((128, 128), Image.Resampling.LANCZOS),
                            dtype=np.float32) / 255
        # GT and pair110 are already white-background/black-ink grayscale.
        # F0/F1 I channels are ink intensity and must be inverted for display.
        tiles = (gt, 1 - f0_ink, 1 - f1_ink, pair_gray)
        ink_fractions = []
        cell_x, cell_y = (index % columns) * cell_w, (index // columns) * cell_h
        draw.text((cell_x + 2, cell_y + 3),
                  f"{row['character']} W{row['writer_id']} S{row['script_id']} row{row_id} seed{seed}",
                  fill=(0, 0, 0))
        for column, array in enumerate(tiles):
            tile = _gray01(array)
            dark_fraction = float((np.asarray(tile.convert("L")) < 128).mean())
            if not 0.001 < dark_fraction < 0.85:
                raise ValueError(f"blank or polarity-invalid {('GT','F0','F1','pair110')[column]} row {row_id}: {dark_fraction}")
            ink_fractions.append(dark_fraction)
            x = cell_x + column * 132
            panel.paste(tile.resize((128, 128), Image.Resampling.LANCZOS), (x, cell_y + 24))
            draw.text((x + 3, cell_y + 10), ("GT", "F0", "F1", "pair110")[column], fill=(0, 0, 0))
        records.append({
            "row_id": row_id, "img_id": row.get("img_id"),
            "writer_id": int(row["writer_id"]), "script_id": int(row["script_id"]),
            "character_id": int(row["character_id"]), "character": row["character"],
            "seed": seed, "steps": 50, "sampler": "Heun", "cfg": 1.0,
            "F0_checkpoint_step": f0_step, "F1_checkpoint_step": f1_step,
            "pair110_checkpoint_step": pair_step, "pair110_weight": "EMA",
            "display_polarity": "all panels white-background/black-ink",
            "ink_fraction_display_order_GT_F0_F1_pair110": ink_fractions,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    panel.save(output_dir / "F0_F1_pair110_panel.png")
    manifest = {
        "rows": records,
        "protocol": {"count": len(records), "base_seed": base_seed, "steps": 50,
                     "solver": "Heun", "cfg": 1.0,
                     "F0_F1_condition": "unconditional geometry generation",
                     "pair110_condition": "writer + script + STD, VAE decoder",
                     "limits": "Same source row identity and initial seed; pair110 has semantic conditions and VAE decode while F0/F1 are unconditional. This is a bounded visual reference, not a matched-conditioning causal comparison."},
    }
    (output_dir / "F0_F1_pair110_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "rows": len(records),
                      "panel": str(output_dir / "F0_F1_pair110_panel.png")}, ensure_ascii=False))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identities", type=Path, required=True)
    parser.add_argument("--fields-dir", type=Path, required=True)
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--f0-step", type=int, required=True)
    parser.add_argument("--f1-step", type=int, required=True)
    parser.add_argument("--pair-step", type=int, required=True)
    parser.add_argument("--seed", type=int, default=9012)
    args = parser.parse_args()
    assemble(args.identities, args.fields_dir, args.pair_manifest, args.output,
             f0_step=args.f0_step, f1_step=args.f1_step, pair_step=args.pair_step,
             base_seed=args.seed)


if __name__ == "__main__":
    main()
