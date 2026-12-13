"""Decode training latents for the same 160 reference IDs as the CFG sweep."""

import numpy as np
import torch
from PIL import Image
from .guidance import root
from .render import load_eval_vae, json, Path


@torch.inference_mode()
def main():
    cfg = json.loads(Path("assets/clean7/s4.json").read_text())
    rows = json.loads((root / "manifest.json").read_text())["rows"]
    ids = [int(row[3]) for row in rows]
    cached = {}
    for path in sorted(Path(cfg["latent_shards_dir"]).glob("shard_*.npz")):
        with np.load(path) as shard:
            sel = np.isin(shard["img_ids"], ids)
            cached.update(zip(shard["img_ids"][sel], shard["latents"][sel]))
    z = torch.from_numpy(np.stack([cached[i] for i in ids])).cuda().float()
    vae = load_eval_vae("cuda", cfg["vae_path"]).eval().requires_grad_(False).to(memory_format=torch.channels_last)
    out = Image.new("RGB", (2048, 5120))
    for i, x in enumerate(z.split(8)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rgb = vae.decode(x / cfg["vae_scaling_factor"] + cfg["vae_shift_factor"]).sample.float()
        assert torch.isfinite(rgb).all()
        for k, pic in enumerate(((rgb.clamp(-1, 1) + 1) * 127.5).permute(0, 2, 3, 1).byte().cpu().numpy()):
            out.paste(Image.fromarray(pic), (k * 256, i * 256))
    out.save(root / "roundtrip.png")


if __name__ == "__main__":
    main()
