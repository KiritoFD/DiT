"""Frozen clean7 EMA probe. One shared noise per character across all eight slots."""

import csv
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from src.eval.decoder import load_eval_vae
from src.loss.flow_matching import FlowMatching
from src.unet.io import load
from src.utils.std_soft_glyph import StdSoftGlyphStore

CHARS = "書其可人月者得作一二天地水龍後長無心年明"
SLOTS = [(0, w) for w in (2, 0, 1, 3)] + [(3, w) for w in (1, 4, 5, 7)]


@torch.inference_mode()
def render(arm, step):
    path = Path(f"runs/{arm}/S4/checkpoints/{step:07d}.pt")
    marker = json.loads(path.with_suffix(".pt.done").read_text())
    assert marker["step"] == step and path.stat().st_size == marker["size"]
    model, cfg, ck = load(path, "cuda", use_ema=True)
    assert ck["train_steps"] == step and cfg.data_csv == "assets/clean7/train.csv"
    assert cfg.pair_fraction == (0.25 if arm == "clean7_pair" else 0)
    del ck
    model.requires_grad_(False).to(memory_format=torch.channels_last)
    vae = load_eval_vae("cuda", cfg.vae_path).eval().requires_grad_(False).to(memory_format=torch.channels_last)
    bank = StdSoftGlyphStore(cfg.std_soft_root, preload=False)
    writers = json.loads(Path(cfg.callig_remap_json).read_text())
    scripts = json.loads(Path(cfg.font_remap_json).read_text())
    data = {}
    with open(cfg.data_csv) as f:
        for r in csv.DictReader(f):
            data.setdefault((int(r["script_id"]), int(r["calligrapher_id"]), r["character"]), r)
    fm = FlowMatching(num_steps=50, sampler="heun")
    t = fm._schedule(50, "cuda")
    out = Path(f"runs/clean7_posters/{arm}_{step}")
    out.mkdir(parents=True, exist_ok=True)
    samples = Image.new("RGB", (256 * 8, 256 * 20))
    refs = Image.new("L", samples.size)
    rows = []
    for i, c in enumerate(CHARS):
        seed = 121201 + i
        z = torch.randn(1, 4, 32, 32, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed))
        z = z.repeat(8, 1, 1, 1).contiguous(memory_format=torch.channels_last)
        kw = dict(
            y_callig=torch.tensor([writers[str(w)] for s, w in SLOTS], device="cuda"),
            y_script=torch.tensor([scripts[str(s)] for s, w in SLOTS], device="cuda"),
            g=torch.stack([bank.get(s, c, sigma=cfg.std_soft_eval_sigma) for s, w in SLOTS])
            .reshape(8, 1, 64, 64)
            .cuda(),
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for j in range(50):
                dt = t[j + 1] - t[j]
                v = fm._v(model, z, t[j].expand(8), kw, 8)
                v2 = fm._v(model, z + dt * v, t[j + 1].expand(8), kw, 8)
                z = z + dt * (0.5 * (v + v2))
            rgb = vae.decode(z.float() / cfg.vae_scaling_factor + cfg.vae_shift_factor).sample.float()
        assert torch.isfinite(rgb).all()
        pixels = ((rgb.clamp(-1, 1) + 1) * 127.5).permute(0, 2, 3, 1).byte().cpu().numpy()
        for k, (s, w) in enumerate(SLOTS):
            r = data[s, w, c]
            pos = (256 * k, 256 * i)
            samples.paste(Image.fromarray(pixels[k]), pos)
            refs.paste(Image.open(r["image_path"]), pos)
            rows.append([seed, c, r["slot_name"], r["img_id"]])
        print(step, c, flush=True)
    samples.save(out / "output.png")
    refs.save(out / "refs.png")
    (out / "manifest.json").write_text(
        json.dumps(dict(checkpoint=str(path), marker=marker, rows=rows), ensure_ascii=False)
    )
    print("done", step, torch.cuda.max_memory_reserved() / 2**30)


if __name__ == "__main__":
    for step in sys.argv[2:]:
        render(sys.argv[1], int(step))
