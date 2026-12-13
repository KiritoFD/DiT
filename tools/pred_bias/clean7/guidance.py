"""Writer-only guidance sweep for clean7, same noise as the EMA poster."""

import torch
from PIL import Image
from .render import CHARS, SLOTS, StdSoftGlyphStore, load, load_eval_vae, FlowMatching, Path, json

root = Path("runs/clean7_posters/clean7_pair_50000")
scales = [0.5, 1.0, 1.5, 2.0]


@torch.inference_mode()
def main():
    manifest = json.loads((root / "manifest.json").read_text())
    model, cfg, ck = load(manifest["checkpoint"], "cuda", use_ema=True)
    assert ck["train_steps"] == 50000 and cfg.pair_fraction == 0.25
    del ck
    model.requires_grad_(False).to(memory_format=torch.channels_last)
    vae = load_eval_vae("cuda", cfg.vae_path).eval().requires_grad_(False).to(memory_format=torch.channels_last)
    bank = StdSoftGlyphStore(cfg.std_soft_root, preload=False)
    writers = json.loads(Path(cfg.callig_remap_json).read_text())
    scripts = json.loads(Path(cfg.font_remap_json).read_text())
    fm = FlowMatching(num_steps=50, sampler="heun")
    t = fm._schedule(50, "cuda")
    grids = [Image.new("RGB", (2048, 5120)) for _ in scales]
    scale = torch.tensor(scales, device="cuda").repeat_interleave(8).view(-1, 1, 1, 1)
    w = torch.tensor([writers[str(w)] for s, w in SLOTS], device="cuda").repeat(len(scales))
    s = torch.tensor([scripts[str(s)] for s, w in SLOTS], device="cuda").repeat(len(scales))
    for i, c in enumerate(CHARS):
        seed = 121201 + i
        z = torch.randn(1, 4, 32, 32, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed))
        z = z.repeat(len(w), 1, 1, 1).contiguous(memory_format=torch.channels_last)
        g = (
            torch.stack([bank.get(sid, c, sigma=cfg.std_soft_eval_sigma) for sid, _ in SLOTS])
            .reshape(8, 1, 64, 64)
            .cuda()
        )
        kw = dict(
            g=g.repeat(2 * len(scales), 1, 1, 1),
            y_script=s.repeat(2),
            y_callig=torch.cat([w, torch.full_like(w, model.num_writers)]),
        )

        def velocity(x, time):
            cond, null = fm._v(model, torch.cat([x, x]), time.expand(2 * len(w)), kw, 8).float().chunk(2)
            return null + scale * (cond - null)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            for j in range(50):
                dt = t[j + 1] - t[j]
                v = velocity(z, t[j])
                v2 = velocity(z + dt * v, t[j + 1])
                z = z + dt * (0.5 * (v + v2))
            rgb = vae.decode(z.float() / cfg.vae_scaling_factor + cfg.vae_shift_factor).sample.float()
        assert torch.isfinite(rgb).all()
        for k, pic in enumerate(((rgb.clamp(-1, 1) + 1) * 127.5).permute(0, 2, 3, 1).byte().cpu().numpy()):
            grids[k // 8].paste(Image.fromarray(pic), (256 * (k % 8), 256 * i))
        print(i, c, flush=True)
    for a, grid in zip(scales, grids):
        grid.save(root / f"cfg{a:.1f}.png")


if __name__ == "__main__":
    main()
