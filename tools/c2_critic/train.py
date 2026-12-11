"""CUDA-only C2 training directly from metadata v2 geometry caches."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from .config import Config, load_config
from .data import C2Dataset, SameGlyphPairBatchSampler, load_slot_mask
from .losses import c2_loss
from .model import C2Critic


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _batch(batch: dict[str, torch.Tensor | int], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor)
            else torch.as_tensor(value, device=device)
            for key, value in batch.items()}


def _branch_pair_2afc(logits: torch.Tensor, target: torch.Tensor,
                      script: torch.Tensor, character: torch.Tensor,
                      slot_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    allowed = slot_mask.index_select(0, script)
    logp = logits.float().masked_fill(~allowed, -torch.inf)
    same = character[:, None].eq(character[None, :])
    same &= script[:, None].eq(script[None, :])
    same &= target[:, None].ne(target[None, :])
    row, col = torch.where(same)
    if row.numel() == 0:
        return torch.zeros((), device=logits.device), torch.zeros((), device=logits.device)
    positive = logp[row, target[row]]
    negative = logp[col, target[row]]
    return (positive > negative).sum(), torch.as_tensor(row.numel(), device=logits.device)


@torch.no_grad()
def validate(model: C2Critic, loader: DataLoader, slot_mask: torch.Tensor,
             device: torch.device) -> dict[str, float | int]:
    model.eval()
    sums = {"loss": 0.0, "G_ce": 0.0, "T_ce": 0.0, "B_ce": 0.0,
            "G_attr": 0.0, "T_attr": 0.0, "B_attr": 0.0}
    correct = {key: torch.zeros((), device=device) for key in ("G", "T", "B")}
    total = torch.zeros((), device=device)
    wins = {key: torch.zeros((), device=device) for key in ("G", "T", "B")}
    pairs = {key: torch.zeros((), device=device) for key in ("G", "T", "B")}
    for raw in loader:
        batch = _batch(raw, device)
        pair_count = torch.zeros((), device=device)
        pair_wins = {key: torch.zeros((), device=device) for key in ("G", "T", "B")}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = model(batch["geom"].contiguous(memory_format=torch.channels_last),
                           batch["std_geom"].contiguous(memory_format=torch.channels_last),
                           batch["image"].contiguous(memory_format=torch.channels_last))
            loss, parts = c2_loss(output, batch["writer_id"], batch["script_id"],
                                  batch["attrs"], slot_mask,
                                  model.attr_mean, model.attr_scale,
                                  batch["character_id"])
        n = batch["writer_id"].shape[0]
        total += n
        sums["loss"] += float(loss.float()) * n
        for key in ("G", "T", "B"):
            sums[f"{key}_ce"] += float(parts[f"{key}_ce"].float()) * n
            sums[f"{key}_attr"] += float(parts[f"{key}_attr"].float()) * n
            prediction = output[key]["slot_logits"].argmax(1)
            correct[key] += (prediction == batch["writer_id"]).sum()
            won, count = _branch_pair_2afc(output[key]["slot_logits"], batch["writer_id"],
                                            batch["script_id"], batch["character_id"], slot_mask)
            pair_wins[key] = won
            pair_count = torch.maximum(pair_count, count)
        for key in ("G", "T", "B"):
            wins[key] += pair_wins[key]
        pairs = {key: value + pair_count for key, value in pairs.items()}
    if total.item() == 0:
        raise RuntimeError("validation loader is empty")
    total_value = int(total)
    result: dict[str, float | int] = {key: value / total_value for key, value in sums.items()}
    for key in ("G", "T", "B"):
        result[f"{key}_slot_accuracy"] = float(correct[key] / total_value)
        result[f"{key}_pair_2afc"] = float(wins[key] / pairs[key].clamp_min(1))
        result[f"{key}_pair_count"] = int(pairs[key])
    return result


def _save(path: Path, model: C2Critic, optimizer: torch.optim.Optimizer,
          epoch: int, step: int, best: float, stale: int,
          history: list[dict[str, object]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "step": step, "best": best, "stale": stale,
                "history": history}, tmp)
    tmp.replace(path)


def train(config: Config) -> dict[str, object]:
    _seed(config.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("C2 requires an NVIDIA CUDA device")
    device = torch.device(config.device)
    if device.type != "cuda":
        raise RuntimeError("C2 requires CUDA")
    train_set = C2Dataset(config.metadata, "train")
    val_set = C2Dataset(config.metadata, "val")
    filtering = C2Dataset.configure_trainable_slots(train_set, val_set)
    slot_mask = load_slot_mask(train_set).to(device)
    for row in val_set.rows:
        script, writer = int(row["c2_script_slot"]), int(row["c2_writer_slot"])
        if script >= slot_mask.shape[0] or writer >= slot_mask.shape[1] or not slot_mask[script, writer]:
            raise ValueError("validation contains a writer/script slot absent from train")
    sampler = SameGlyphPairBatchSampler(train_set, config.batch_size, config.seed)
    train_loader = DataLoader(train_set, batch_sampler=sampler,
                              num_workers=config.num_workers, pin_memory=True,
                              persistent_workers=config.num_workers > 0)
    val_loader = DataLoader(val_set, batch_size=config.batch_size, shuffle=False,
                            num_workers=config.num_workers, pin_memory=True,
                            persistent_workers=config.num_workers > 0)
    model = C2Critic(slot_mask.shape[1], slot_mask.shape[0]).to(
        device, memory_format=torch.channels_last).train()
    attr_values = torch.from_numpy(np.stack([
        np.asarray(train_set._attrs[int(row["row_id"])], dtype=np.float32)
        for row in train_set.rows])).to(device)
    attr_mean = attr_values.mean(0)
    attr_scale = attr_values.std(0, unbiased=False).clamp_min(1e-4)
    model.set_attr_stats(attr_mean, attr_scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr,
                                  weight_decay=config.weight_decay, fused=True)
    output_dir = Path(config.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    start_epoch, step, best, stale = 0, 0, float("inf"), 0
    history: list[dict[str, object]] = []
    if config.resume:
        state = torch.load(config.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, step = int(state["epoch"]) + 1, int(state["step"])
        best, stale, history = float(state["best"]), int(state["stale"]), list(state["history"])
    (output_dir / "config.json").write_text(json.dumps(config.__dict__, indent=2) + "\n", encoding="utf-8")
    (output_dir / "slot_filter.json").write_text(
        json.dumps(filtering, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for epoch in range(start_epoch, config.epochs):
        sampler.set_epoch(epoch)
        model.train()
        for raw in train_loader:
            batch = _batch(raw, device)
            geom = batch["geom"].contiguous(memory_format=torch.channels_last)
            std_geom = batch["std_geom"].contiguous(memory_format=torch.channels_last)
            image = batch["image"].contiguous(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(geom, std_geom, image)
                loss, parts = c2_loss(output, batch["writer_id"], batch["script_id"],
                                      batch["attrs"], slot_mask,
                                      model.attr_mean, model.attr_scale,
                                      batch["character_id"])
            torch._assert(torch.isfinite(loss), "C2 loss is non-finite")
            loss.backward()
            if step == 0:
                for name in ("geometry", "direction", "brush"):
                    parameters = [p for p in getattr(model, name).parameters() if p.requires_grad]
                    grad_norm = torch.stack([p.grad.float().square().sum() for p in parameters]).sum()
                    torch._assert(torch.isfinite(grad_norm) & (grad_norm > 0),
                                  f"C2 {name} gradient is missing or invalid")
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % config.log_every == 0 or step == 1:
                print(json.dumps({"epoch": epoch, "step": step, "loss": float(loss.detach()),
                                  **{key: float(value.detach()) for key, value in parts.items()}},
                                 ensure_ascii=False), flush=True)
        metrics = validate(model, val_loader, slot_mask, device)
        val_loss = float(metrics["loss"])
        improved = val_loss < best
        stale = stale + 1 if not improved else 0
        best = min(best, val_loss)
        row = {"epoch": epoch, "step": step, **metrics}
        history.append(row)
        _save(output_dir / "latest.pt", model, optimizer, epoch, step, best, stale, history)
        if improved:
            _save(output_dir / "best.pt", model, optimizer, epoch, step, best, stale, history)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if stale >= config.patience:
            break
    result = {"epochs": len(history), "steps": step, "best_val_loss": best,
              "history": history, "accepted_for_generator": False,
              "slot_filter": filtering,
              "missing_acceptance": ["怀素专属原型损失", "独立2AFC复核", "字符分类探针"]}
    result["excluded_rows"] = filtering["excluded_rows"]
    (output_dir / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
    train_set.close()
    val_set.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(train(load_config(args.config)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
