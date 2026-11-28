#!/usr/bin/env python3
"""P0：冻结 4.85B MOSS 主干 + LoRA r16 + S4 条件，2000 updates。

数据：assets/moss_calli/latents（latents.f16.bin + index.csv）+
      assets/moss_calli/glyphs（(script_id,character)->64px base mask）。
采样（doc §6.3）：50% Null Writer（全量书法）/ 50% Top10 真实 Writer；
      t ~ sigmoid(N(0,1))；z_t=(1-t)z0+t*eps；v*=eps-z0；MSE fp32。
优化：LoRA lr1e-4 / 条件 lr1e-4，AdamW(0.9,0.999) eps1e-8 wd0.01，
      clip1.0，warmup100 + cosine，EMA0.999，microbatch 默认4 accum到eff32。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

LATENT_SHAPE = (128, 16, 16)
SIGMA_MIN, SIGMA_MAX, SIGMA_STEP = 0.4, 1.0, 0.05
EVAL_SIGMA = 0.65


# ------------------------------------------------------------------ data
class MossDataset:
    """latent mmap + index.csv + glyph bank + writer 映射。"""

    def __init__(self, lat_dir: Path, glyph_dir: Path, writer_map: dict,
                 split_npz: Path | None = None, split_name: str = "train",
                 device: str = "cpu"):
        self.lat_dir = Path(lat_dir)
        idx_csv = self.lat_dir / "index.csv"
        rows = []
        with open(idx_csv, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                r["_lat"] = int(r["row_idx"])   # latent memmap 行号（权威）
                rows.append(r)
        if split_npz is not None:
            z = np.load(split_npz)
            keep = set(z[split_name].tolist())
            # split 索引对应 index.csv 行序（0..N-1）
            rows = [r for i, r in enumerate(rows) if i in keep]
        self.rows = rows
        self.n = len(rows)
        # latent 行号（cache 顺序）!= 过滤后列表位置；用 index.csv 的 row_idx
        self.lat_idx = np.asarray([r["_lat"] for r in rows], np.int64)
        self.rng = np.random.default_rng(20261115)
        self.noise_gen = torch.Generator().manual_seed(20261115)
        contract = json.loads((self.lat_dir / "latent_contract.json").read_text())
        self.latents = np.memmap(self.lat_dir / "latents.f16.bin",
                                 dtype=np.float16, mode="r",
                                 shape=(contract["latents_shape"][0],) + LATENT_SHAPE)
        # latent 行序 == index.csv 行序（cache_latents 保证）
        assert self.n <= contract["latents_shape"][0]

        # ---- writer 映射：calligrapher_id -> slot(0..9 real / 10 null) ----
        self.writer_of_row = np.full(self.n, 10, np.int64)
        slot_rows = {s: [] for s in range(10)}
        for i, r in enumerate(rows):
            cid = int(r["calligrapher_id"])
            slot = writer_map.get(str(cid), writer_map.get(cid, 10))
            slot = int(slot)
            if slot < 10:
                self.writer_of_row[i] = slot
                slot_rows[slot].append(i)
        self.slot_rows = {s: np.asarray(v, np.int64) for s, v in slot_rows.items()}
        self.all_rows = np.arange(self.n, dtype=np.int64)

        # ---- glyph bank：(script_id, character) -> base mask ----
        gidx = glyph_dir / "index.csv"
        self.glyph_keys = []
        self.glyph_pos = {}
        images = []
        with open(gidx, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                key = (int(r["script_id"]), r["character"])
                self.glyph_pos[key] = len(self.glyph_keys)
                self.glyph_keys.append(key)
                images.append(np.asarray(
                    Image.open(glyph_dir / r["path"]).convert("L"),
                    dtype=np.uint8))
        self.glyph_base = np.stack(images)                    # [K,64,64] u8
        # sigma 网格 materialize（同 StdSoftGlyphStore 约定）
        n = int(round((SIGMA_MAX - SIGMA_MIN) / SIGMA_STEP))
        grid = [round(SIGMA_MIN + i * SIGMA_STEP, 6) for i in range(n + 1)]
        if not any(abs(g - EVAL_SIGMA) < 1e-9 for g in grid):
            grid.append(EVAL_SIGMA)
            grid.sort()
        self.sigma_levels = {round(s, 6): j for j, s in enumerate(grid)}
        K, H, W = self.glyph_base.shape
        stack = np.zeros((len(grid), K, H, W), dtype=np.uint8)
        for j, s in enumerate(grid):
            for i in range(K):
                im = Image.fromarray(self.glyph_base[i], mode="L")
                if s > 0:
                    im = im.filter(ImageFilter.GaussianBlur(s))
                stack[j, i] = np.asarray(im, dtype=np.uint8)
        self.glyph_stack = torch.from_numpy(stack)            # [S,K,64,64] u8
        self.glyph_stack.share_memory_()
        del images, stack
        print(f"[data] rows={self.n} glyphs={K} sigma_levels={len(grid)} "
              f"slot_sizes={{ {', '.join(f'{s}:{len(v)}' for s, v in self.slot_rows.items() if len(v))} }}",
              flush=True)

    def sample_batch(self, batch: int):
        """返回 z0[B,128,16,16] f32 / g[B,1,64,64] f32 / writer / script。"""
        rng = self.rng
        n_null = batch // 2
        idx = np.empty(batch, np.int64)
        # null 半：全量随机，writer 强制 Null(10)
        idx[:n_null] = rng.choice(self.all_rows, n_null, replace=False)
        # real 半：slot 均匀 -> slot 内随机
        slots = rng.integers(0, 10, batch - n_null)
        for j, s in enumerate(slots):
            rows = self.slot_rows[int(s)]
            if len(rows) == 0:
                idx[n_null + j] = rng.choice(self.all_rows)
            else:
                idx[n_null + j] = rows[rng.integers(0, len(rows))]
        writer_np = np.concatenate([
            np.full(n_null, 10, np.int64), slots.astype(np.int64)])

        z0 = torch.from_numpy(
            np.stack([self.latents[int(self.lat_idx[i])] for i in idx])).float()

        # glyph：按 (script_id, character) 查表；缺失回退 (script, '一') 再缺失回退全零
        g = np.zeros((batch, 1, 64, 64), np.float32)
        sig = np.empty(batch, np.float64)
        sig_level = np.empty(batch, np.int64)
        for j, i in enumerate(idx):
            r = self.rows[int(i)]
            key = (int(r["script_id"]), r["character"])
            gi = self.glyph_pos.get(key)
            if gi is None:
                gi = self.glyph_pos.get((int(r["script_id"]), "一"), 0)
            s = rng.uniform(SIGMA_MIN, SIGMA_MAX)
            lvl = min(self.sigma_levels, key=lambda x: abs(x - s))
            sig_level = self.sigma_levels[lvl]
            g[j, 0] = self.glyph_stack[sig_level, gi].numpy() / 255.0
        g = torch.from_numpy(g)

        writer = torch.from_numpy(writer_np)
        script = torch.tensor([int(self.rows[int(i)]["script_id"])
                               for i in idx], dtype=torch.long)
        return z0, g, writer, script


# ------------------------------------------------------------------ train
def build_model(model_dir: Path, device: str, dtype=torch.bfloat16,
                num_writers=10, num_scripts=12):
    from src.moss_calli.model import NoTextMOSS
    from src.moss_calli.weight_loader import load_backbone
    model = NoTextMOSS(dim=3072, ffn_dim=8192, num_heads=24, num_layers=42,
                       num_writers=num_writers, num_scripts=num_scripts,
                       style_sites=(15, 27, 39))
    model = model.to(device=device, dtype=dtype)
    manifest = load_backbone(model, model_dir,
                             manifest_path=None)
    print(f"[p0] backbone loaded transfer={manifest['transfer_keys']} "
          f"numel={manifest['transfer_numel']}", flush=True)
    return model, manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--latents", required=True, type=Path)
    ap.add_argument("--glyphs", required=True, type=Path)
    ap.add_argument("--writer-map", required=True, type=Path)
    ap.add_argument("--split-npz", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--updates", type=int, default=2000)
    ap.add_argument("--effective-batch", type=int, default=32)
    ap.add_argument("--microbatch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--cond-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--no-checkpoint", action="store_true",
                    help="关闭逐 block activation checkpoint（省显存换速度）")
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--max-steps-bench", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    writer_map = json.loads(args.writer_map.read_text())
    data = MossDataset(args.latents, args.glyphs, writer_map,
                       args.split_npz, "train", device)

    model, manifest = build_model(args.model_dir, device)

    # ---- 冻结主干，再注入 LoRA（顺序：先冻结->inject->核对训练参数表）----
    for p in model.parameters():
        p.requires_grad_(False)
    from src.moss_calli.lora import inject_lora
    lora_info = inject_lora(model, rank=args.lora_rank, alpha=args.lora_rank)
    # 参数分组：LoRA FP32 + 条件模块可训练；其余（含 backbone）冻结。
    # 注意 inject_lora 在冻结之后调用，lora_A/B 默认 requires_grad=True，
    # 必须按名字显式归类，不能依赖 requires_grad 现状。
    lora_params, cond_params = [], []
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad_(True)
            lora_params.append(p)
        elif name.startswith(("glyph", "style_rep", "style_inj", "script")):
            p.requires_grad_(True)
            cond_params.append(p)
        else:
            p.requires_grad_(False)
    trainable = lora_params + cond_params
    n_lora = sum(p.numel() for p in lora_params)
    n_cond = sum(p.numel() for p in cond_params)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"[p0] lora={lora_info} lora_params={n_lora/1e6:.1f}M "
          f"cond_params={n_cond/1e6:.1f}M frozen={frozen/1e9:.2f}B", flush=True)
    assert n_lora == lora_info["n_lora_params"]

    model.gradient_checkpointing = not args.no_checkpoint
    model.train()

    # EMA（只对可训练参数）
    ema = {n: p.detach().clone().float() for n, p in model.named_parameters()
           if p.requires_grad}

    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": args.lr},
         {"params": cond_params, "lr": args.cond_lr}],
        betas=(0.9, 0.999), eps=1e-8, weight_decay=args.weight_decay)

    def lr_at(step):
        if step < args.warmup:
            return step / max(args.warmup, 1)
        p = (step - args.warmup) / max(args.updates - args.warmup, 1)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    start = 0
    if args.resume and args.resume.exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        sd = {k: v for k, v in ck["model"].items()}
        model.load_state_dict(sd, strict=False)
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        ema = ck["ema"]
        start = ck["step"]
        torch.set_rng_state(ck["rng_cpu"])
        torch.cuda.set_rng_state(ck["rng_cuda"])
        np.random.set_state(ck["rng_np"])
        print(f"[p0] resume @{start}", flush=True)

    micro, eff = args.microbatch, args.effective_batch
    assert eff % micro == 0
    accum = eff // micro
    noise_gen = torch.Generator(device=device).manual_seed(args.seed + 1)

    log_path = out / "train_log.jsonl"
    t0 = time.time()
    run_updates = args.updates - start
    if args.max_steps_bench:
        run_updates = min(run_updates, args.max_steps_bench)

    model.train()
    for step in range(start, start + run_updates):
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for mb in range(accum):
            z0, g, writer, script = data.sample_batch(micro)
            z0 = z0.to(device, non_blocking=True)
            g = g.to(device=device, dtype=torch.bfloat16, non_blocking=True)
            writer = writer.to(device)
            script = script.to(device)
            eps = torch.randn(z0.shape, device=device, generator=noise_gen)
            t = torch.sigmoid(torch.randn(micro, device=device,
                                          generator=noise_gen))
            z_t = (1 - t.view(-1, 1, 1, 1)) * z0 + t.view(-1, 1, 1, 1) * eps
            target = (eps - z0).float()
            pred = model(z_t, t, g, writer, script)
            loss = F.mse_loss(pred.float(), target,
                              reduction="mean") * (micro / eff)
            loss.backward()
            tot_loss += float(loss) * (eff / micro)
        gn = torch.nn.utils.clip_grad_norm_(trainable, args.clip)
        opt.step()
        sched.step()
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in ema:
                    ema[n].mul_(args.ema_decay).add_(
                        p.detach().float(), alpha=1 - args.ema_decay)
        if (step + 1) % 10 == 0 or step == start:
            rec = {"step": step + 1, "loss": tot_loss / accum,
                   "gn": float(gn), "lr": opt.param_groups[0]["lr"],
                   "s": round(time.time() - t0, 1),
                   "mem_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            print("[p0]", json.dumps(rec), flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        if (step + 1) % args.save_every == 0 or step + 1 == start + run_updates:
            ck = {"step": step + 1, "model": {n: p.detach().cpu()
                                             for n, p in model.named_parameters()
                                             if p.requires_grad},
                  "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                  "ema": {k: v.cpu() for k, v in ema.items()},
                  "rng_cpu": torch.get_rng_state(),
                  "rng_cuda": torch.cuda.get_rng_state(),
                  "rng_np": np.random.get_state(),
                  "config": vars(args), "lora_info": lora_info}
            torch.save(ck, out / f"ckpt_{step+1:05d}.pt")
            print(f"[p0] saved ckpt_{step+1:05d}.pt", flush=True)

    print(f"[p0] done {run_updates} updates in {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
