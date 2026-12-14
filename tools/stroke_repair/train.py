"""pred50k repair arms: R0 parent replay, R1 masked pixels, R2 plus CFG distillation."""
import argparse
import copy
import csv
import json
import math
import random
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.train.ckpt import WRITER, build_checkpoint, drain_ckpt
from src.unet.io import Config, build, diffusion
from src.utils.std_soft_glyph import StdSoftGlyphStore
from tools.stroke_repair.repair_losses import repair_losses, stack_masks


class LatentRows(torch.utils.data.Dataset):
    def __init__(self, rows, shards):
        self.rows = rows
        self.shards = shards

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        shard, offset = row["_latent"]
        z = self.shards[shard]["latents"][offset]
        return torch.from_numpy(z), index


def load_rows(root):
    with (root / "train.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    cache = json.loads((root / "cache_complete.json").read_text())
    shards, lookup = [], {}
    for i, item in enumerate(cache["shards"]):
        data = np.load(item["path"], mmap_mode="r")
        shards.append({"latents": data["latents"]})
        for j, iid in enumerate(data["img_ids"]):
            lookup[int(iid)] = (i, j)
    for row in rows:
        row["_latent"] = lookup[int(row["img_id"])]
    return rows, shards


def weights(rows, manifest):
    n = len(rows)
    base = np.full(n, 0.7 / n, dtype=np.float64)
    if manifest:
        selected = np.zeros(n, dtype=bool)
        with open(manifest, encoding="utf-8-sig") as stream:
            ids = {int(r["img_id"]) for r in csv.DictReader(stream)}
        for i, row in enumerate(rows):
            selected[i] = int(row["img_id"]) in ids
        base[selected] += 0.3 / selected.sum()
    return torch.from_numpy(base / base.sum())


def glyphs(store, rows, indices, font_map):
    values = []
    for i in indices:
        row = rows[int(i)]
        script = int(row["script_id"])
        values.append(store.get(script, row["character"], sigma=0.65))
    return torch.stack(values).float().cuda()


def load_ink(rows, indices):
    values = []
    for i in indices:
        path = rows[int(i)]["image_path"]
        with Image.open(path) as image:
            values.append(1 - np.asarray(image.convert("L").resize((256, 256), Image.Resampling.BICUBIC), dtype=np.float32) / 255)
    return np.stack(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    parent = torch.load(cfg["parent"], map_location="cpu", weights_only=False)
    assert parent["train_steps"] == 50000 and set(parent) == {"architecture", "ema", "config", "train_steps"}
    model_cfg = Config(**parent["config"])
    assert model_cfg.style_matrix_repr == 2 and model_cfg.style_matrix_injection == 1
    model = build(model_cfg).cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(parent["ema"], strict=True)
    model.train()
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    del parent
    root = Path("assets/clean7")
    rows, shards = load_rows(root)
    store = StdSoftGlyphStore(str(root / "std_bbox64"), preload=False)
    probabilities = weights(rows, cfg["manifest"])
    generator = torch.Generator().manual_seed(cfg["seed"])
    dataset = LatentRows(rows, shards)
    sampler = torch.utils.data.WeightedRandomSampler(probabilities, cfg["steps"] * cfg["batch"], replacement=True, generator=generator)
    loader = DataLoader(dataset, batch_size=cfg["batch"], sampler=sampler, num_workers=0, pin_memory=True)
    flow = diffusion(model_cfg)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=0.02, fused=True)
    vae = None
    if cfg["arm"] != "R0":
        from diffusers import AutoencoderKL
        vae = AutoencoderKL.from_pretrained(model_cfg.vae_path, local_files_only=True).cuda().float().eval().requires_grad_(False)
        vae.to(memory_format=torch.channels_last)
    run = Path(cfg["output"])
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    started = time.monotonic()
    log = (run / "train.jsonl").open("a", buffering=1)
    trainable = [p for p in model.parameters() if p.requires_grad]
    font_map = {int(k): int(v) for k, v in json.loads((root / "font_remap.json").read_text()).items()}
    groups = {}
    for row_index, row in enumerate(rows):
        groups.setdefault((font_map[int(row["script_id"])], row["character"]), []).append(row_index)
    group_indices = {key: torch.tensor(value) for key, value in groups.items()}
    row_writers = torch.tensor([int(row["calligrapher_id"]) for row in rows])
    eligible = torch.tensor([i for key, values in groups.items() if len({int(rows[i]["calligrapher_id"]) for i in values}) > 1 for i in values])
    for step, (z_batch, index_batch) in enumerate(loader, 1):
        indices = index_batch.numpy().tolist()
        if cfg["pair_fraction"]:
            count = int(cfg["batch"] * cfg["pair_fraction"])
            anchors = eligible[torch.randint(len(eligible), (count,))].tolist()
            indices[:count] = anchors
            z_batch = torch.from_numpy(np.stack([shards[rows[i]["_latent"][0]]["latents"][rows[i]["_latent"][1]] for i in indices]))
        z = z_batch.cuda(non_blocking=True).float().to(memory_format=torch.channels_last)
        glyph = glyphs(store, rows, indices, font_map)
        writer = torch.tensor([int(rows[i]["calligrapher_id"]) for i in indices], device="cuda")
        script = torch.tensor([font_map[int(rows[i]["script_id"])] for i in indices], device="cuda")
        t = flow.sample_t(len(z), z.device)
        noise = torch.randn_like(z)
        base = getattr(model, "backbone", model)
        all_drop = torch.rand(len(z), device=z.device) < base.drop_all
        wd = all_drop | (torch.rand(len(z), device=z.device) < model.drop_writer)
        sd = all_drop | (torch.rand(len(z), device=z.device) < base.drop_script)
        w_in = torch.where(wd, model.num_writers, writer)
        s_in = torch.where(sd, model.num_scripts, script)
        progress = min(1.0, step / cfg["ramp"])
        lr = cfg["lr"] * min(1.0, step / cfg["warmup"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        micro = cfg["microbatch"]
        base_losses = []
        for begin in range(0, len(z), micro):
            part = slice(begin, begin + micro)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                terms = flow.training_losses(model, z[part], t[part], dict(g=glyph[part], y_callig=w_in[part], y_script=s_in[part]), noise=noise[part])
            (terms["loss"].mean() * len(z[part]) / len(z)).backward()
            base_losses.append(terms["loss"].detach().mean())
        base_norm = torch.stack([p.grad.norm() for p in trainable if p.grad is not None]).norm()
        if cfg["pair_fraction"]:
            count = int(cfg["batch"] * cfg["pair_fraction"])
            pair_ids = []
            for i in indices[:count]:
                row = rows[i]
                candidates = group_indices[(font_map[int(row["script_id"])], row["character"])]
                candidates = candidates[row_writers[candidates] != int(row["calligrapher_id"])]
                pair_ids.append(int(candidates[torch.randint(len(candidates), (1,))]))
            pz = torch.from_numpy(np.stack([shards[rows[i]["_latent"][0]]["latents"][rows[i]["_latent"][1]] for i in pair_ids])).cuda().float()
            other = torch.tensor([int(rows[i]["calligrapher_id"]) for i in pair_ids], device="cuda")
            assert bool((other != writer[:count]).all())
            pair_gradients = [torch.zeros_like(p) if p.grad is not None else None for p in trainable]
            for begin in range(0, count, cfg["pair_microbatch"]):
                end = min(begin + cfg["pair_microbatch"], count)
                part = slice(begin, end)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    a = model(flow._interp(z[part], noise[part], t[part]), t[part] * 1000, y_callig=writer[part], y_script=script[part], g=glyph[part], condition_dropped=True)
                    b = model(flow._interp(pz[part], noise[part], t[part]), t[part] * 1000, y_callig=other[part], y_script=script[part], g=glyph[part], condition_dropped=True)
                pair_loss = F.mse_loss(a.float() - b.float(), (pz[part] - z[part]).float()) * (end - begin) / len(z)
                gradients = torch.autograd.grad(pair_loss, trainable, allow_unused=True)
                for accumulator, gradient in zip(pair_gradients, gradients):
                    if gradient is not None:
                        accumulator += gradient
                del a, b, pair_loss, gradients
            pair_norm = torch.stack([g.norm() for g in pair_gradients if g is not None]).norm()
            pair_scale = (base_norm * cfg["pair_gradient_ratio"] / pair_norm.clamp_min(1e-12)).clamp(max=1)
            for parameter, gradient in zip(trainable, pair_gradients):
                if gradient is not None and parameter.grad is not None:
                    parameter.grad += gradient * pair_scale
            del pz, pair_gradients
        auxiliary = {}
        if cfg["arm"] != "R0" and step % cfg["aux_every"] == 0:
            aux_count = cfg["aux_batch"]
            aux_indices = np.random.default_rng(cfg["seed"] + step).choice(len(rows), aux_count, p=probabilities.numpy(), replace=False).tolist()
            az = torch.from_numpy(np.stack([shards[rows[i]["_latent"][0]]["latents"][rows[i]["_latent"][1]] for i in aux_indices])).cuda().float()
            ag = glyphs(store, rows, aux_indices, font_map)
            aw = torch.tensor([int(rows[i]["calligrapher_id"]) for i in aux_indices], device="cuda")
            ass = torch.tensor([font_map[int(rows[i]["script_id"])] for i in aux_indices], device="cuda")
            at = cfg["t_min"] + (cfg["t_max"] - cfg["t_min"]) * torch.rand(aux_count, device="cuda")
            an = torch.randn_like(az)
            ax = flow._interp(az, an, at)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                av = model(ax, at * 1000, y_callig=aw, y_script=ass, g=ag, condition_dropped=True)
            x0 = (ax - at[:, None, None, None] * av.float()).requires_grad_(True)
            decoded = vae.decode(x0 / model_cfg.vae_scaling_factor + model_cfg.vae_shift_factor).sample.float()
            pred = ((1 - decoded.mean(1, keepdim=True)) * 0.5).clamp(0, 1)
            ink = load_ink(rows, aux_indices)
            masks = stack_masks(ink)
            target = torch.from_numpy(ink[:, None]).cuda().float()
            thin_loss, edge_loss, extra_loss = repair_losses(pred, target, masks, cfg["tau"])
            budgets = {"thin": 0.03, "edge": 0.015, "extra": 0.005, "distill": 0.05}
            for name, loss in (("thin", thin_loss), ("edge", edge_loss), ("extra", extra_loss)):
                gradients = torch.autograd.grad(loss * progress * budgets[name], trainable, allow_unused=True, retain_graph=True)
                norm = torch.stack([g.norm() for g in gradients if g is not None]).norm()
                scale = (base_norm * budgets[name] * progress / norm.clamp_min(1e-12)).clamp(max=1)
                auxiliary[name] = float(loss.detach())
                auxiliary[name + "_grad_ratio"] = float(norm * scale / base_norm.clamp_min(1e-12))
                for parameter, gradient in zip(trainable, gradients):
                    if gradient is not None and parameter.grad is not None:
                        parameter.grad += gradient * scale
            if cfg["arm"] == "R2":
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    uc = teacher(ax, at * 1000, y_callig=aw, y_script=ass, g=ag, condition_dropped=True)
                    un = teacher(ax, at * 1000, y_callig=torch.full_like(aw, model.num_writers), y_script=ass, g=ag, condition_dropped=True)
                    guided = un + cfg["teacher_cfg"] * (uc - un)
                distill = F.mse_loss(av.float(), guided.float())
                distill_params = [p for p in model.parameters() if p.requires_grad]
                gradients = torch.autograd.grad(distill * progress * budgets["distill"], distill_params, allow_unused=True, retain_graph=True)
                norm = torch.stack([g.norm() for g in gradients if g is not None]).norm()
                scale = (base_norm * budgets["distill"] * progress / norm.clamp_min(1e-12)).clamp(max=1)
                for parameter, gradient in zip(distill_params, gradients):
                    if gradient is not None and parameter.requires_grad:
                        parameter.grad += gradient * scale
                auxiliary["distill"] = float(distill.detach())
                auxiliary["distill_grad_ratio"] = float(norm * scale / base_norm.clamp_min(1e-12))
            auxiliary["pixel_mass_delta"] = float((pred.mean((1, 2, 3)) - target.mean((1, 2, 3))).abs().mean().detach())
            del x0, decoded, pred, masks, target, av, az, ag, ax, an, at
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_([ep for ep, mp in zip(ema.parameters(), model.parameters()) if mp.requires_grad], [p for p in model.parameters() if p.requires_grad], 1 - cfg["ema_decay"])
            for ep, mp in zip(ema.parameters(), model.parameters()):
                if not mp.requires_grad:
                    ep.copy_(mp)
            for eb, mb in zip(ema.buffers(), model.buffers()):
                if eb.is_floating_point():
                    eb.lerp_(mb, 1 - cfg["ema_decay"])
                else:
                    eb.copy_(mb)
        if step == 1 or step % 10 == 0 or (cfg["arm"] != "R0" and step % cfg["aux_every"] == 0):
            torch.cuda.synchronize()
            record = dict(step=step, fm=float(torch.stack(base_losses).mean()), grad_norm=float(norm), lr=lr,
                          steps_per_s=step / (time.monotonic() - started), **auxiliary)
            log.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
        if step % cfg["save_every"] == 0 or step == cfg["steps"]:
            path = run / "checkpoints" / f"{step:07d}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint = dict(architecture=model_cfg.architecture, ema=ema.state_dict(), delta=model.state_dict(),
                              config=model_cfg.__dict__, train_steps=step, optimizer=optimizer.state_dict())
            WRITER.submit(checkpoint, str(path))
            drain_ckpt(None, strict=True)
    log.close()
    (run / "completion.json").write_text(json.dumps(dict(step=cfg["steps"], checkpoint=str(run / "checkpoints" / f"{cfg['steps']:07d}.pt"))))


if __name__ == "__main__":
    main()
