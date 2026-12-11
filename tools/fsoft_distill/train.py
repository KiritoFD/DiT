"""Train the Fsoft student against cached Fhard geometry targets.

Launch with ``python tools/fsoft_distill/train.py --config CONFIG.json``.
The runner is CUDA-only and deliberately fails at the first malformed cache,
shape mismatch, non-finite loss, or missing gradient.
"""
import argparse
from pathlib import Path
import json
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from tools.fsoft_distill.config import load_config
from tools.fsoft_distill.data import GeometryDataset
from tools.fsoft_distill.model import FSoftUNet


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if logits.shape != target.shape or target.shape[1] != 5:
        raise ValueError(f"Fsoft shape mismatch: logits={logits.shape}, target={target.shape}")
    binary = F.binary_cross_entropy_with_logits(logits[:, :2], target[:, :2])
    fields = F.smooth_l1_loss(logits[:, 2:].tanh(), target[:, 2:])
    skeleton_weight = 1.0 + 4.0 * target[:, 1:2]
    weighted_fields = ((logits[:, 2:].tanh() - target[:, 2:]).abs() * skeleton_weight).mean()
    return binary + fields + weighted_fields


def _save(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
          epoch: int, step: int, loss: float) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "step": step, "loss": loss}, tmp)
    tmp.replace(path)


def train(cfg) -> dict:
    _seed(cfg.seed)
    device = torch.device(cfg.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Fsoft requires an available NVIDIA CUDA device")
    dataset = GeometryDataset(cfg.cache_dir, cfg.max_rows)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True,
                        num_workers=cfg.num_workers, pin_memory=True, drop_last=False)
    model = FSoftUNet(cfg.base_channels).to(device=device, memory_format=torch.channels_last)
    if cfg.compile_model:
        model = torch.compile(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay, fused=True)
    start_epoch = 0
    step = 0
    if cfg.resume:
        state = torch.load(cfg.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"]) + 1
        step = int(state["step"])
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        for image, target in loader:
            image = image.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(image)
                loss = _loss(logits, target)
            torch._assert(torch.isfinite(loss), "Fsoft loss is non-finite")
            loss.backward()
            gradients = torch.stack([p.grad.detach().norm() for p in model.parameters() if p.grad is not None])
            torch._assert(torch.isfinite(gradients).all() & (gradients > 0).any(),
                          "Fsoft gradients are missing, zero, or non-finite")
            optimizer.step()
            step += 1
            if step % cfg.log_every == 0:
                loss_value = float(loss.detach().item())
                history.append({"step": step, "epoch": epoch, "loss": loss_value})
                print(f"step={step} epoch={epoch} loss={loss_value:.6f}", flush=True)
        if (epoch + 1) % cfg.save_every == 0:
            last = history[-1]["loss"] if history else float("nan")
            _save(out / "latest.pt", model, optimizer, epoch, step, last)
            (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"epochs": cfg.epochs - start_epoch, "steps": step, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    result = train(load_config(args.config))
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

