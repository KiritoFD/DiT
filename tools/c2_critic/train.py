"""Train C2 from a real Sprint 1 payload.

Example::

    python -m tools.c2_critic.train --data runs/kg_s4_agile/c2_train.pt \
        --output runs/kg_s4_agile/critic/c2.pt --steps 1000 --device cuda

The payload is intentionally external to this package.  ``--smoke`` runs a
small synthetic shape/gradient check only and never writes a checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from .data import C2Dataset
from .losses import c2_loss
from .model import C2Critic


def _assert_finite_nonzero_gradients(model: C2Critic) -> None:
    for branch_name in ("geometry", "direction", "brush"):
        params = [p for p in getattr(model, branch_name).parameters() if p.requires_grad]
        if not params or any(p.grad is None for p in params):
            raise AssertionError(f"C2 branch {branch_name} has a missing gradient")
        norm = torch.stack([p.grad.float().square().sum() for p in params]).sum().sqrt()
        torch._assert(torch.isfinite(norm) & (norm > 0), f"C2 branch {branch_name} gradient invalid")


def smoke(device: torch.device) -> dict[str, object]:
    torch.manual_seed(0)
    model = C2Critic(8, 3).to(device).train()
    geom = torch.rand(2, 5, 128, 128, device=device)
    std = torch.rand_like(geom)
    image = torch.rand(2, 1, 256, 256, device=device)
    target = torch.tensor([0, 1], device=device)
    script = torch.tensor([0, 1], device=device)
    attrs = torch.rand(2, 24, device=device)
    slot_mask = torch.ones(3, 8, dtype=torch.bool, device=device)
    output = model(geom, std, image)
    loss, parts = c2_loss(output, target, script, attrs, slot_mask)
    if not torch.isfinite(loss):
        raise AssertionError("C2 smoke loss is not finite")
    loss.backward()
    _assert_finite_nonzero_gradients(model)
    return {"loss": float(loss.detach()), "branches": list(output), "parts": sorted(parts)}


def train(args: argparse.Namespace) -> dict[str, object]:
    device = torch.device(args.device)
    dataset = C2Dataset(args.data)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True,
                        num_workers=args.workers, pin_memory=device.type == "cuda",
                        drop_last=True)
    model = C2Critic(dataset.slot_mask.shape[1], dataset.slot_mask.shape[0]).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                                  fused=device.type == "cuda")
    slot_mask = dataset.slot_mask.to(device)
    step = 0
    for batch in loader:
        if step >= args.steps:
            break
        step += 1
        geom = batch["geom"].to(device, non_blocking=True)
        std_geom = batch["std_geom"].to(device, non_blocking=True)
        image = batch["image"].to(device, non_blocking=True)
        target = batch["writer_id"].to(device, non_blocking=True)
        script = batch["script_id"].to(device, non_blocking=True)
        attrs = batch["attrs"].to(device, non_blocking=True)
        character = batch["character_id"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = model(geom, std_geom, image)
            loss, parts = c2_loss(output, target, script, attrs, slot_mask,
                                  character=character)
        if step == 1 and not torch.isfinite(loss):
            raise AssertionError("C2 step 1 loss is not finite")
        loss.backward()
        if step == 1:
            _assert_finite_nonzero_gradients(model)
        clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.log_every == 0 or step == 1:
            row = {"step": step, "loss": float(loss.detach()),
                   **{key: float(value.detach()) for key, value in parts.items()}}
            print(json.dumps(row), flush=True)
    if step < args.steps:
        raise RuntimeError(f"data exhausted after {step} steps, requested {args.steps}")
    output = {"model": model.state_dict(), "num_slots": model.num_slots,
              "num_scripts": model.num_scripts, "num_attrs": model.num_attrs,
              "steps": step}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(out.suffix + ".tmp")
    torch.save(output, temp)
    temp.replace(out)
    return {"output": str(out), "steps": step}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("c2.pt"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.smoke:
        print(json.dumps(smoke(device), ensure_ascii=False), flush=True)
        return
    if args.data is None:
        raise ValueError("--data is required unless --smoke is set")
    print(json.dumps(train(args), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
