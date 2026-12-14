"""Capture CFG2 teacher velocities on generated pred50k Heun trajectories."""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.loss.flow_matching import FlowMatching
from src.unet.io import load
from src.utils.std_soft_glyph import StdSoftGlyphStore
from tools.stroke_repair.diagnose import decode, load_vae, sample
from tools.stroke_repair.evaluate import read_rows, select_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/stroke_repair/teacher_trajectories_raw")
    parser.add_argument("--microbatch", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(8)
    if not torch.cuda.is_available():
        raise RuntimeError("Teacher trajectory capture requires CUDA")
    model, cfg, checkpoint = load("runs/serve_incoming/runs/clean7_pair/S4/checkpoints/0050000.pt", "cuda", use_ema=True)
    if checkpoint["train_steps"] != 50000:
        raise ValueError("Teacher must be pred50k EMA")
    model.eval().requires_grad_(False).to(memory_format=torch.channels_last)
    rows = read_rows("assets/clean7/train.csv")
    base = select_rows(rows, 200, "宋徽宗_楷")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["character"], int(row["script_id"]))].append(row)
    seeds = (11, 29, 47, 71, 101, 131, 173, 211, 257, 307, 419, 487, 557, 631, 701, 787)
    rng = np.random.default_rng(20261215)
    expanded, metadata = [], []
    for seed in seeds:
        for index, base_row in enumerate(base):
            pool = groups[(base_row["character"], int(base_row["script_id"]))]
            row = pool[int(rng.integers(len(pool)))]
            expanded.append(row)
            metadata.append((seed, index, row))
    writers = json.loads(Path(cfg.callig_remap_json).read_text())
    scripts = json.loads(Path(cfg.font_remap_json).read_text())
    bank = StdSoftGlyphStore(cfg.std_soft_root, preload=False)
    conditions = []
    for row in expanded:
        sid, wid = int(row["script_id"]), int(row["calligrapher_id"])
        conditions.append((scripts[str(sid)], writers[str(wid)],
                           bank.get(sid, row["character"], sigma=cfg.std_soft_eval_sigma).reshape(1, 64, 64)))
    generator = torch.Generator(device="cuda").manual_seed(20261215)
    noise = torch.randn(len(expanded), 4, 32, 32, device="cuda", generator=generator).cpu().numpy()
    flow = FlowMatching(num_steps=50, sampler="heun")
    times = flow._schedule(50, "cuda")
    requested = (0.15, 0.3, 0.5, 0.7, 0.9)
    capture_steps = {int(torch.argmin((times[:-1] - value).abs())): i for i, value in enumerate(requested)}
    captured_times = np.array([float(times[next(step for step, slot in capture_steps.items() if slot == i)])
                               for i in range(len(requested))], dtype=np.float32)
    snapshots = [[] for _ in requested]
    velocities = [[] for _ in requested]
    final_latents = []
    started = time.monotonic()
    for begin in range(0, len(expanded), args.microbatch):
        stop = min(begin + args.microbatch, len(expanded))
        part = conditions[begin:stop]
        script = torch.tensor([x[0] for x in part], device="cuda")
        writer = torch.tensor([x[1] for x in part], device="cuda")
        glyph = torch.stack([x[2] for x in part]).cuda().float()
        z = torch.from_numpy(noise[begin:stop]).cuda().float().contiguous(memory_format=torch.channels_last)

        def guided(x, t):
            paired = dict(y_script=script.repeat(2), g=glyph.repeat(2, 1, 1, 1),
                          y_callig=torch.cat((writer, torch.full_like(writer, model.num_writers))),
                          condition_dropped=True)
            velocity = flow._v(model, torch.cat((x, x)), t.repeat(2), paired, 4).float()
            conditional, unconditional = velocity.chunk(2)
            return unconditional + 2.0 * (conditional - unconditional)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            for step in range(50):
                dt = times[step + 1] - times[step]
                v1 = guided(z, times[step].expand(stop - begin))
                if step in capture_steps:
                    slot = capture_steps[step]
                    snapshots[slot].append(z.float().cpu().numpy().astype(np.float16))
                    velocities[slot].append(v1.cpu().numpy().astype(np.float16))
                v2 = guided(z + dt * v1, times[step + 1].expand(stop - begin))
                z = z + dt * (v1 + v2) * 0.5
        final_latents.append(z.float().cpu().numpy())
        if (begin // args.microbatch) % 100 == 0:
            print(f"trajectory groups {stop}/{len(expanded)} elapsed {(time.monotonic()-started)/60:.1f}m", flush=True)
    z_all = np.concatenate([np.concatenate(items) for items in snapshots])
    v_all = np.concatenate([np.concatenate(items) for items in velocities])
    t_all = np.repeat(captured_times, len(expanded))
    img_ids = np.asarray([int(row["img_id"]) for row in expanded], dtype=np.int64)
    trajectory_ids = np.tile(img_ids, len(requested))
    vae = load_vae(cfg.vae_path)
    cfg2_images = decode(vae, np.concatenate(final_latents), cfg, args.microbatch)
    cfg1_latents = sample(model, cfg, bank, expanded, noise, 50, 1.0, args.microbatch)
    cfg1_images = decode(vae, cfg1_latents, cfg, args.microbatch)
    gt = np.stack([np.asarray(Image.open(row["image_path"]).convert("L"), dtype=np.uint8)
                   for row in expanded])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "trajectories.npz", z=z_all, t=t_all, v=v_all,
                        trajectory_img_ids=trajectory_ids, group_img_ids=img_ids,
                        cfg1=cfg1_images, cfg2=cfg2_images, gt=gt)
    with (output / "selection.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("seed", "index", "character", "img_id", "script_id", "calligrapher_id"))
        writer.writeheader()
        for flat, (seed, index, row) in enumerate(metadata):
            writer.writerow(dict(seed=seed, index=index, character=row["character"], img_id=row["img_id"],
                                 script_id=row["script_id"], calligrapher_id=row["calligrapher_id"]))
    (output / "contract.json").write_text(json.dumps(dict(groups=len(expanded), snapshots=requested,
                                                             cfg_scale=2.0, heun_steps=50,
                                                             noise_seed=20261215), indent=2))
    print(f"captured {len(expanded)} groups, {len(t_all)} trajectory states in {(time.monotonic()-started)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
