"""Sample a fixed identity list from pair110 in the isolated serving runtime."""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image


def sample_pair110(rows_path: Path, checkpoint: Path, serving_root: Path,
                   output: Path, steps: int = 50, seed: int = 9012) -> list[dict]:
    serving_root = serving_root.resolve()
    package = __import__("types").ModuleType("src")
    package.__path__ = [str(serving_root / "src")]
    sys.modules["src"] = package
    utils = __import__("types").ModuleType("src.utils")
    utils.__path__ = [str(serving_root / "src/utils")]
    sys.modules["src.utils"] = utils
    sys.path.insert(0, str(serving_root))
    sys.path.insert(0, str(serving_root / "tools/gradio_ui"))

    from app_s4 import generate, glyph_store
    from src.unet.io import load

    if not torch.cuda.is_available():
        raise RuntimeError("pair110 panel sampling requires CUDA")
    device = torch.device("cuda")
    checkpoint = checkpoint.resolve()
    model, config, checkpoint_state = load(str(checkpoint), device="cuda", use_ema=True)
    registry = SimpleNamespace(
        model=model, cfg=config,
        ck={key: checkpoint_state[key] for key in ("train_steps", "decoder_ema", "decoder")
            if key in checkpoint_state},
        current=str(checkpoint), device=device,
    )
    del checkpoint_state
    gc.collect()
    glyph_store()  # fail before the first sample if the serving condition bank is absent
    output.mkdir(parents=True, exist_ok=True)
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    records = []
    for index, row in enumerate(rows):
        raw_script = int(row["script_id"])
        model_script = int(json.loads(Path(config.font_remap_json).read_text(encoding="utf-8"))[str(raw_script)])
        row_seed = seed + index
        image, message = generate(
            registry, int(row["writer_id"]), model_script, steps, 1.0,
            row_seed, "heun", 0.0, char=str(row["character"]),
            raw_script_id=raw_script,
        )
        if image is None:
            raise RuntimeError(f"pair110 sample failed for row {row['row_id']}: {message}")
        if image.shape != (256, 256, 3) or not np.isfinite(image).all():
            raise ValueError(f"invalid pair110 image for row {row['row_id']}: {image.shape}")
        path = output / f"row_{int(row['row_id'])}.png"
        Image.fromarray(image.astype(np.uint8)).save(path)
        records.append({**row, "seed": row_seed, "steps": steps, "sampler": "heun",
                        "cfg": 1.0, "checkpoint": str(checkpoint),
                        "checkpoint_step": int(registry.ck["train_steps"]),
                        "checkpoint_state": "EMA", "output": str(path),
                        "message": message})
        del image
    manifest = output / "manifest.json"
    manifest.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    torch.cuda.synchronize()
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--serving-root", type=Path, default=Path("/root/Workspace/DiT-serving-S4"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=9012)
    args = parser.parse_args()
    records = sample_pair110(args.rows, args.checkpoint, args.serving_root,
                             args.output, args.steps, args.seed)
    print(json.dumps({"samples": len(records), "output": str(args.output),
                      "checkpoint_step": records[0]["checkpoint_step"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
