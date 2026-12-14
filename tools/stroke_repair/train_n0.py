"""Pred50k N0 replay with optional offline CFG2 trajectory distillation for N1."""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.train.ckpt import WRITER, drain_ckpt
from src.unet.io import diffusion, load
from src.utils.std_soft_glyph import StdSoftGlyphStore
from tools.posttrain_1203.supervision.datasets import WeightedPairEpochSampler
from tools.stroke_repair.train import LatentRows, glyphs, load_rows
from tools.style_matrix.velocity_pair import PairBudget


def train(cfg):
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("N0 training requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    parent_path = Path(cfg["parent"])
    model, model_cfg, parent = load(parent_path, "cuda", use_ema=True)
    if parent["train_steps"] != 50000 or set(parent) != {"architecture", "ema", "config", "train_steps"}:
        raise ValueError("N0 parent must be the pred50k EMA-only checkpoint")
    model.train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    del parent
    root = Path(cfg["data_root"])
    rows, shards = load_rows(root)
    sampler = WeightedPairEpochSampler(rows, cfg["batch"], cfg["seed"], cfg["pair_fraction"], cfg["steps"])
    loader = DataLoader(LatentRows(rows, shards), batch_size=cfg["batch"], sampler=sampler,
                        num_workers=0, pin_memory=True)
    store = StdSoftGlyphStore(str(root / "std_bbox64"), preload=False)
    font_map = {int(k): int(v) for k, v in json.loads((root / "font_remap.json").read_text()).items()}
    pair_rows = {int(r["img_id"]): {"character": r["character"], "script": r["script"],
                                    "calligrapher": r["calligrapher"]} for r in rows}
    row_index_by_id = {int(row["img_id"]): i for i, row in enumerate(rows)}
    trajectory = None
    if cfg.get("teacher_trajectories"):
        with np.load(cfg["teacher_trajectories"]) as data:
            trajectory = {key: data[key] for key in ("z", "t", "v", "trajectory_img_ids")}
    flow, optimizer = diffusion(model_cfg), torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=0.02, fused=True)
    budget = PairBudget(target=cfg["pair_gradient_ratio"])
    run = Path(cfg["output"])
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    trainable = [p for p in model.parameters() if p.requires_grad]
    started = time.monotonic()
    with (run / "train.jsonl").open("a", buffering=1) as log:
        for step, (z_batch, indices) in enumerate(loader, 1):
            index_list = indices.tolist()
            z = z_batch.cuda(non_blocking=True).float().to(memory_format=torch.channels_last)
            g = glyphs(store, rows, index_list, font_map)
            writer = torch.tensor([int(rows[i]["calligrapher_id"]) for i in index_list], device="cuda")
            script = torch.tensor([font_map[int(rows[i]["script_id"])] for i in index_list], device="cuda")
            t, noise = flow.sample_t(len(z), z.device), torch.randn_like(z)
            base = getattr(model, "backbone", model)
            all_drop = torch.rand(len(z), device=z.device) < base.drop_all
            wd = all_drop | (torch.rand(len(z), device=z.device) < model.drop_writer)
            sd = all_drop | (torch.rand(len(z), device=z.device) < base.drop_script)
            conditions = dict(g=g, y_callig=torch.where(wd, model.num_writers, writer),
                              y_script=torch.where(sd, model.num_scripts, script), condition_dropped=True)
            lr = cfg["lr"] * min(1.0, step / cfg["warmup"]) * 0.5 * (1 + math.cos(math.pi * step / cfg["steps"]))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            base_losses = []
            for begin in range(0, len(z), cfg["microbatch"]):
                part = slice(begin, begin + cfg["microbatch"])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    terms = flow.training_losses(model, z[part], t[part],
                                                 {key: value[part] if torch.is_tensor(value) else value
                                                  for key, value in conditions.items()},
                                                 noise=noise[part])
                (terms["loss"].mean() * len(z[part]) / len(z)).backward()
                base_losses.append(terms["loss"].detach().mean())
            fm_norm = torch.stack([p.grad.float().square().sum() for p in trainable if p.grad is not None]).sum().sqrt()
            batch = {"img_id": torch.tensor([int(rows[i]["img_id"]) for i in index_list])}
            pair_loss = budget.backward(model, z, g, writer, script, batch, pair_rows,
                                        cfg["pair_fraction"], cfg["pair_microbatch"], step)
            distill_loss = None
            distill_ratio = 0.0
            if trajectory is not None:
                selected = torch.randint(len(trajectory["t"]), (cfg["distill_batch"],))
                ids = [row_index_by_id[int(i)] for i in trajectory["trajectory_img_ids"][selected.numpy()].tolist()]
                tz = torch.from_numpy(trajectory["z"][selected.numpy()].astype(np.float32)).cuda().contiguous(
                    memory_format=torch.channels_last)
                tt = torch.from_numpy(trajectory["t"][selected.numpy()]).cuda().float()
                target_velocity = torch.from_numpy(trajectory["v"][selected.numpy()].astype(np.float32)).cuda()
                tg = glyphs(store, rows, ids, font_map)
                tw = torch.tensor([int(rows[i]["calligrapher_id"]) for i in ids], device="cuda")
                ts = torch.tensor([font_map[int(rows[i]["script_id"])] for i in ids], device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    prediction = model(tz, tt * 1000, y_callig=tw, y_script=ts, g=tg,
                                       condition_dropped=True)
                distill_loss = torch.nn.functional.mse_loss(prediction.float(), target_velocity)
                gradients = torch.autograd.grad(distill_loss, trainable, allow_unused=True)
                raw_norm = torch.stack([g.float().square().sum() for g in gradients if g is not None]).sum().sqrt()
                scale = (fm_norm * cfg["distill_gradient_ratio"] / raw_norm.clamp_min(1e-12)).clamp(max=1)
                distill_ratio = float(raw_norm * scale / fm_norm.clamp_min(1e-12))
                for parameter, gradient in zip(trainable, gradients):
                    if gradient is not None and parameter.grad is not None:
                        parameter.grad.add_(gradient * scale)
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_([ep for ep, mp in zip(ema.parameters(), model.parameters()) if mp.requires_grad],
                                     [p for p in model.parameters() if p.requires_grad], 1 - cfg["ema_decay"])
                for ep, mp in zip(ema.parameters(), model.parameters()):
                    if not mp.requires_grad:
                        ep.copy_(mp)
                for eb, mb in zip(ema.buffers(), model.buffers()):
                    eb.lerp_(mb, 1 - cfg["ema_decay"]) if eb.is_floating_point() else eb.copy_(mb)
            if step == 1 or step % 10 == 0:
                torch.cuda.synchronize()
                record = dict(step=step, fm=float(torch.stack(base_losses).mean()), pair=float(pair_loss),
                              pair_ratio=budget.state["ratio"], grad_norm=float(norm), lr=lr,
                              steps_per_s=step / (time.monotonic() - started))
                if distill_loss is not None:
                    record.update(distill=float(distill_loss.detach()), distill_grad_ratio=distill_ratio)
                log.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
            if step % cfg["save_every"] == 0 or step == cfg["steps"]:
                checkpoint = dict(architecture=model_cfg.architecture, ema=ema.state_dict(), delta=model.state_dict(),
                                  config=model_cfg.__dict__, train_steps=step, optimizer=optimizer.state_dict(),
                                  velocity_pair_calibration=budget.state)
                path = run / "checkpoints" / f"{step:07d}.pt"
                WRITER.submit(checkpoint, str(path))
                drain_ckpt(None, strict=True)
    (run / "completion.json").write_text(json.dumps(dict(step=cfg["steps"], parent=str(parent_path))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    train(json.loads(parser.parse_args().config.read_text()))


if __name__ == "__main__":
    main()
