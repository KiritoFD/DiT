"""Render paired Xingshu trajectories in the isolated S4 inference environment."""
import argparse
import json
import sys
from pathlib import Path
from types import ModuleType

import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
SERVE = ROOT.parent / "DiT-serving-S4"
ARMS = {
    "pair110": ("S4_top8_flux_full_posttrain_1205_std_envelope_pair", 110000, "domain"),
    "parent100": ("S4_top8_flux_full_100k", 100000, "parent100"),
}
WRITERS = [1, 4, 5, 7]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, default="pair110")
    run, step, directory = ARMS[parser.parse_args().arm]
    checkpoint = SERVE / "assets/flux-full/runs" / run / "checkpoints" / f"{step:07d}.pt"
    out = ROOT / "runs/pred_bias_1212" / directory
    # The serving bundle intentionally omits training-only imports in src.utils.
    for key in ("src", "src.utils"):
        pkg = ModuleType(key)
        pkg.__path__ = [str(SERVE / key.replace(".", "/"))]
        sys.modules[key] = pkg
    sys.path[:0] = [str(SERVE), str(SERVE / "tools/gradio_ui")]
    from app_s4 import GLYPH_ROOT, glyph_store
    from src.eval.decoder import load_eval_vae
    from src.loss.flow_matching import FlowMatching
    from src.unet.io import load

    model, cfg, ck = load(checkpoint, device="cuda", use_ema=True)
    assert ck["train_steps"] == step and ck["args"].shift == 1.0
    assert "decoder" not in ck and "decoder_ema" not in ck
    del ck
    model.requires_grad_(False).to(memory_format=torch.channels_last)
    assert Path(cfg.vae_path).is_dir()
    vae = load_eval_vae("cuda", cfg.vae_path).eval().requires_grad_(False).to(memory_format=torch.channels_last)
    writer_map = json.loads(Path(cfg.callig_remap_json).read_text())
    assert [writer_map[str(w)] for w in WRITERS] == WRITERS
    script = json.loads(Path(cfg.font_remap_json).read_text())["3"]
    assert script == 1
    fm = FlowMatching(num_steps=50, sampler="heun")
    times = fm._schedule(50, "cuda")
    torch.testing.assert_close(times[35], torch.tensor(0.3, device="cuda"))
    samples = []
    for index, char in enumerate("書其可人月者得作"):
        seed = 121201 + index
        gen = torch.Generator(device="cuda").manual_seed(seed)
        z = torch.randn(1, 4, 32, 32, device="cuda", generator=gen).repeat(4, 1, 1, 1)
        glyph = glyph_store().get(3, char, sigma=cfg.std_soft_eval_sigma)
        kw = dict(y_callig=torch.tensor(WRITERS, device="cuda"),
                  y_script=torch.full((4,), script, device="cuda"),
                  g=glyph.reshape(1, 1, 64, 64).cuda().repeat(4, 1, 1, 1))
        z = z.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(50):
                dt = times[i + 1] - times[i]
                v = fm._v(model, z, times[i].expand(4), kw, 4)
                if i == 35:
                    # Use the corrected ODE state at t=.3, never the previous Euler proposal.
                    one_step = z - times[i] * v.float()
                v2 = fm._v(model, z + dt * v, times[i + 1].expand(4), kw, 4)
                z = z + dt * (0.5 * (v + v2))
            for stage, latent in (("final", z), ("t03", one_step)):
                base = latent.float() / cfg.vae_scaling_factor + cfg.vae_shift_factor
                rgb = vae.decode(base).sample.float()
                assert rgb.shape == (4, 3, 256, 256) and torch.isfinite(rgb).all()
                pixels = ((rgb.clamp(-1, 1) + 1) * 127.5).permute(0, 2, 3, 1).byte().cpu().numpy()
                folder = out / stage / str(seed)
                folder.mkdir(parents=True, exist_ok=True)
                for w, image in zip(WRITERS, pixels, strict=True):
                    path = folder / f"{w}.png"
                    Image.fromarray(image).save(path)
                    samples.append(dict(stage=stage, seed=seed, char=char, writer=w,
                                        path=str(path.relative_to(out))))
        print(char, seed, len(samples), flush=True)
    info = dict(checkpoint=str(checkpoint), step=step, weights="ema", vae=cfg.vae_path,
                std=str(GLYPH_ROOT), sigma=cfg.std_soft_eval_sigma, script_raw=3, script_model=script,
                solver="heun", steps=50, cfg=1, shift=1, probe="x(t=.3) - .3 * v(x(t=.3),.3)",
                peak_mib=torch.cuda.max_memory_allocated() / 2**20, rows=samples)
    (out / "samples.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    print(info["peak_mib"])


if __name__ == "__main__":
    main()
