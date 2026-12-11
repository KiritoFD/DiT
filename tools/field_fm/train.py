from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from .config import Config
from .data import GeometryMemmap
from .losses import flow_matching_loss
from .model import FieldUNet


def train(config: Config) -> None:
    assert torch.cuda.is_available(), "Field-FM requires an NVIDIA CUDA device"
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    device = torch.device("cuda")
    dataset = GeometryMemmap(config.metadata, config.mode)
    assert len(dataset) > 0
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    model = FieldUNet(dataset.channels, config.base_channels).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=0.01, fused=True
    )
    output = Path(config.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(config.__dict__, indent=2), encoding="utf-8")
    model.train()
    step = 0
    while step < config.max_steps:
        for clean in loader:
            step += 1
            clean = clean.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            t = torch.rand(clean.shape[0], device=device)
            noise = torch.randn_like(clean)
            x_t = (1 - t[:, None, None, None]) * clean + t[:, None, None, None] * noise
            target = noise - clean
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                prediction = model(x_t, t)
                loss, parts = flow_matching_loss(
                    prediction,
                    target,
                    x_t,
                    clean,
                    t,
                    config.mode,
                    config.consistency_weight,
                    config.sdf_ink_sign,
                    config.sdf_margin,
                )
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step % 50 == 0 or step == 1:
                print(
                    f"step={step} loss={loss.detach().float().item():.6f} "
                    f"base={parts['base'].float().item():.6f} "
                    f"consistency={parts['consistency'].float().item():.6f}",
                    flush=True,
                )
            if step % config.checkpoint_every == 0 or step == config.max_steps:
                checkpoint = output / "latest.pt"
                temp = output / "latest.pt.tmp"
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, temp)
                os.replace(temp, checkpoint)
            if step == config.max_steps:
                break
    dataset.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a 128x128 Field-FM model")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    train(Config.from_json(args.config))


if __name__ == "__main__":
    main()
