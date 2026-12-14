"""Render the frozen clean7 panel for an arbitrary repair checkpoint."""
import csv
import json
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.decoder import load_eval_vae
from src.loss.flow_matching import FlowMatching
from src.unet.io import load
from src.utils.std_soft_glyph import StdSoftGlyphStore
from tools.pred_bias.clean7.render import CHARS, SLOTS


@torch.inference_mode()
def main():
    checkpoint = Path(sys.argv[1])
    output = Path(sys.argv[2])
    step = int(checkpoint.stem)
    marker = json.loads(checkpoint.with_suffix(".pt.done").read_text())
    assert marker["step"] == step and marker["size"] == checkpoint.stat().st_size
    model, cfg, ck = load(checkpoint, "cuda", use_ema=True)
    assert ck["train_steps"] == step
    del ck
    model.requires_grad_(False).to(memory_format=torch.channels_last)
    vae = load_eval_vae("cuda", cfg.vae_path).eval().requires_grad_(False).to(memory_format=torch.channels_last)
    bank = StdSoftGlyphStore(cfg.std_soft_root, preload=False)
    writers = json.loads(Path(cfg.callig_remap_json).read_text())
    scripts = json.loads(Path(cfg.font_remap_json).read_text())
    data = {}
    with open(cfg.data_csv) as stream:
        for row in csv.DictReader(stream):
            data.setdefault((int(row["script_id"]), int(row["calligrapher_id"]), row["character"]), row)
    flow = FlowMatching(num_steps=50, sampler="heun")
    times = flow._schedule(50, "cuda")
    output.mkdir(parents=True, exist_ok=True)
    samples = Image.new("RGB", (256 * 8, 256 * 20))
    refs = Image.new("L", samples.size)
    rows = []
    for i, char in enumerate(CHARS):
        seed = 121201 + i
        z = torch.randn(1, 4, 32, 32, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed))
        z = z.repeat(8, 1, 1, 1).contiguous(memory_format=torch.channels_last)
        kwargs = dict(
            y_callig=torch.tensor([writers[str(w)] for s, w in SLOTS], device="cuda"),
            y_script=torch.tensor([scripts[str(s)] for s, w in SLOTS], device="cuda"),
            g=torch.stack([bank.get(s, char, sigma=cfg.std_soft_eval_sigma) for s, w in SLOTS]).reshape(8, 1, 64, 64).cuda(),
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for j in range(50):
                dt = times[j + 1] - times[j]
                v1 = flow._v(model, z, times[j].expand(8), kwargs, 8)
                v2 = flow._v(model, z + dt * v1, times[j + 1].expand(8), kwargs, 8)
                z = z + dt * (0.5 * (v1 + v2))
            rgb = vae.decode(z.float() / cfg.vae_scaling_factor + cfg.vae_shift_factor).sample.float()
        pixels = ((rgb.clamp(-1, 1) + 1) * 127.5).permute(0, 2, 3, 1).byte().cpu().numpy()
        for k, (script, writer) in enumerate(SLOTS):
            row = data[script, writer, char]
            samples.paste(Image.fromarray(pixels[k]), (256 * k, 256 * i))
            refs.paste(Image.open(row["image_path"]), (256 * k, 256 * i))
            rows.append([seed, char, row["slot_name"], row["img_id"]])
        print(step, char, flush=True)
    samples.save(output / "output.png")
    refs.save(output / "refs.png")
    (output / "manifest.json").write_text(json.dumps(dict(checkpoint=str(checkpoint), marker=marker, rows=rows), ensure_ascii=False))
    print("peak_gib", torch.cuda.max_memory_reserved() / 2**30)


if __name__ == "__main__":
    main()
