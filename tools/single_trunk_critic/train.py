"""Train one matched M_img/M_T/M_full trunk from the geometry memmap."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from .config import Config
from .data import FieldDataset, SameGlyphSampler
from .model import SingleTrunkCritic, loss_fn


def move_batch(batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor)
            else torch.as_tensor(value, device=device) for key, value in batch.items()}


def model_input(features: torch.Tensor, channels: tuple[int, ...]) -> torch.Tensor:
    selected = torch.zeros((len(features), 5, 128, 128), device=features.device, dtype=features.dtype)
    selected[:, list(channels)] = features
    return selected.contiguous(memory_format=torch.channels_last)


def save(path: Path, model: SingleTrunkCritic, optimizer: torch.optim.Optimizer,
         epoch: int, step: int, best: float, stale: int, history: list[dict],
         attr_mean: torch.Tensor, attr_scale: torch.Tensor, batch_offset: int) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "step": step, "best": best, "stale": stale,
                "history": history, "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "attr_mean": attr_mean.detach().cpu(), "attr_scale": attr_scale.detach().cpu(),
                "batch": batch_offset}, temporary)
    temporary.replace(path)


@torch.no_grad()
def validate(model: SingleTrunkCritic, loader: DataLoader, slot_mask: torch.Tensor,
             dataset: FieldDataset, device: torch.device) -> dict:
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    attr_sum = 0.0
    for raw in loader:
        batch = move_batch(raw, device)
        x = model_input(batch["features"], dataset.channels)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(x)
        allowed = slot_mask[batch["script"]]
        predicted = output["writer_logits"].float().masked_fill(~allowed, -torch.inf).argmax(1)
        _, parts = loss_fn(output, batch["writer"], batch["attrs"], batch["script"],
                           batch["character_id"], slot_mask,
                           torch.as_tensor(dataset.attr_mean, device=device),
                           torch.as_tensor(dataset.attr_scale, device=device))
        n = int(batch["writer"].shape[0])
        total += n
        correct += int((predicted == batch["writer"]).sum())
        loss_sum += float(parts["ce"] + 0.25 * parts["attr"]) * n
        attr_sum += float(parts["attr"]) * n
    if not total:
        raise RuntimeError("validation loader is empty")
    return {"rows": total, "loss": loss_sum / total,
            "attr_huber": attr_sum / total, "slot_accuracy": correct / total}


@torch.no_grad()
def evaluate_pairs(model: SingleTrunkCritic, loader: DataLoader, slot_mask: torch.Tensor,
                   dataset: FieldDataset, device: torch.device) -> dict:
    groups = {}
    for raw in loader:
        batch = move_batch(raw, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(model_input(batch["features"], dataset.channels))["writer_logits"].float()
        for index in range(len(logits)):
            key = (int(batch["script_raw"][index]), int(batch["character_id"][index]))
            groups.setdefault(key, []).append((int(batch["writer"][index]),
                                                int(batch["writer_raw"][index]),
                                                logits[index].cpu().tolist()))
    matrix = {}
    scripts = {}
    for (script, _character), rows in groups.items():
        for left_index, (left_slot, left_raw, left_logits) in enumerate(rows):
            for right_slot, right_raw, right_logits in rows[left_index + 1:]:
                if left_slot == right_slot:
                    continue
                key = f"{min(left_raw, right_raw)}:{max(left_raw, right_raw)}"
                pair = matrix.setdefault(key, {"wins": 0, "decisions": 0, "scripts": {}})
                for slot, rival, values in ((left_slot, right_slot, left_logits),
                                            (right_slot, left_slot, right_logits)):
                    correct = int(values[slot] > values[rival])
                    pair["wins"] += correct
                    pair["decisions"] += 1
                    local = pair["scripts"].setdefault(str(script), [0, 0])
                    local[0] += correct
                    local[1] += 1
                    total = scripts.setdefault(str(script), [0, 0])
                    total[0] += correct
                    total[1] += 1
    pair_matrix = {key: {"writer_raw": [int(x) for x in key.split(":")], **value,
                          "accuracy": value["wins"] / value["decisions"],
                          "by_script": {script: {"wins": nums[0], "decisions": nums[1],
                                                        "accuracy": nums[0] / nums[1]}
                                        for script, nums in value["scripts"].items()}}
                   for key, value in matrix.items()}
    decisions = sum(value["decisions"] for value in matrix.values())
    wins = sum(value["wins"] for value in matrix.values())
    return {"rows": len(dataset), "same_script_glyph_groups": len(groups),
            "decisions": decisions, "accuracy": wins / decisions if decisions else float("nan"),
            "by_script": {script: {"wins": nums[0], "decisions": nums[1],
                                   "accuracy": nums[0] / nums[1]}
                          for script, nums in scripts.items()},
            "writer_matrix": pair_matrix,
            "caveat": "validation rows and pairs are reused; development evidence only, not generator admission"}


@torch.no_grad()
def independent_pair_eval(model: SingleTrunkCritic, dataset: FieldDataset,
                          device: torch.device, seed: int, draws: int = 1024) -> dict:
    """Draw re-sampled validation pair decisions from same-script/glyph groups."""
    rng = np.random.default_rng(seed)
    groups = {}
    for index, row in enumerate(dataset.rows):
        groups.setdefault((int(row["script_slot"]), int(row["character_id"])), {}).setdefault(
            int(row["writer_slot"]), []).append(index)
    groups = [(key, writers) for key, writers in groups.items() if len(writers) >= 2]
    if not groups:
        raise ValueError("no validation same-script/glyph cross-writer groups")
    draws_list = []
    for _ in range(draws):
        _key, writers = groups[int(rng.integers(len(groups)))]
        left_writer, right_writer = rng.choice(np.asarray(sorted(writers)), 2, replace=False)
        draws_list.append((int(rng.choice(writers[int(left_writer)])),
                           int(rng.choice(writers[int(right_writer)]))))
    wins = 0
    by_script = {}
    for start in range(0, len(draws_list), 32):
        draw_batch = draws_list[start:start + 32]
        left = [dataset[left_index] for left_index, _ in draw_batch]
        right = [dataset[right_index] for _, right_index in draw_batch]
        half = len(draw_batch)
        features = torch.stack([row["features"] for row in left + right]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(model_input(features, dataset.channels))
        logits = output["writer_logits"].float().cpu().numpy()
        for index, (left_row, right_row) in enumerate(zip(left, right)):
            left_writer, right_writer = left_row["writer"], right_row["writer"]
            score = int(logits[index, left_writer] > logits[index, right_writer])
            score += int(logits[index + half, right_writer] > logits[index + half, left_writer])
            wins += score
            totals = by_script.setdefault(str(left_row["script_raw"]), [0, 0])
            totals[0] += score
            totals[1] += 2
    return {"draws": draws, "decisions": draws * 2, "wins": wins,
            "accuracy": wins / (draws * 2),
            "by_script": {key: {"wins": values[0], "decisions": values[1],
                                "accuracy": values[0] / values[1]}
                          for key, values in by_script.items()},
            "sampling": "uniform validation glyph group, then distinct writer pair",
            "caveat": "Repeated draws reuse finite validation rows; they are pair decisions, not independent new images."}


def train(config: Config) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("single-trunk experiment is CUDA-only")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    device = torch.device(config.device)
    train_data = FieldDataset(config.metadata, "train", config.arm)
    val_data = FieldDataset(config.metadata, "val", config.arm)
    if train_data.writer_map != val_data.writer_map or train_data.script_map != val_data.script_map:
        raise ValueError("train/val slot maps differ")
    train_sampler = SameGlyphSampler(train_data, config.batch_size, config.seed)
    train_loader = DataLoader(train_data, batch_sampler=train_sampler, num_workers=config.num_workers,
                              pin_memory=True, persistent_workers=config.num_workers > 0)
    val_loader = DataLoader(val_data, batch_size=config.batch_size, shuffle=False,
                            num_workers=config.num_workers, pin_memory=True,
                            persistent_workers=config.num_workers > 0)
    slot_mask = torch.zeros(len(train_data.script_map), len(train_data.writer_map), dtype=torch.bool,
                            device=device)
    for row in train_data.rows:
        slot_mask[train_data.script_map[int(row["script_slot"])],
                  train_data.writer_map[int(row["writer_slot"])]] = True
    attrs = np.stack([np.asarray(train_data.attrs[int(row["row_id"])], dtype=np.float32)
                      for row in train_data.rows])
    attrs = torch.from_numpy(attrs).to(device)
    attr_mean = attrs.mean(0)
    attr_scale = attrs.std(0, unbiased=False).clamp_min(1e-4)
    model = SingleTrunkCritic(len(train_data.writer_map)).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay, fused=True)
    output = Path(config.output)
    output.mkdir(parents=True, exist_ok=True)
    start_epoch, step, best, stale, batch_offset = 0, 0, float("inf"), 0, 0
    history: list[dict] = []
    if config.resume:
        state = torch.load(config.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, step = state["epoch"], state["step"]
        best, stale, history, batch_offset = state["best"], state["stale"], state["history"], state["batch"]
        attr_mean = state["attr_mean"].to(device)
        attr_scale = state["attr_scale"].to(device)
        torch.set_rng_state(state["rng"].cpu())
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng"]])
    if config.resume and batch_offset == 0 and step and not history:
        metrics = validate(model, val_loader, slot_mask, val_data, device)
        metrics["pair_2afc"] = evaluate_pairs(model, val_loader, slot_mask, val_data, device)
        metrics["sampled_pair_2afc"] = independent_pair_eval(
            model, val_data, device, config.seed + start_epoch, draws=1024)
        row = {"arm": config.arm, "epoch": start_epoch, "step": step, **metrics}
        history.append(row)
        best, stale = metrics["loss"], 0
        save(output / "latest.pt", model, optimizer, start_epoch, step, best, stale, history,
             attr_mean, attr_scale, 0)
        save(output / "best.pt", model, optimizer, start_epoch, step, best, stale, history,
             attr_mean, attr_scale, 0)
        print(json.dumps(row), flush=True)
        start_epoch += 1
    slot_filter = {"arm": config.arm, "input_channels": list(train_data.channels),
                   "fixed_model_input_channels": 5,
                   "single_writer_scripts_excluded": train_data.excluded_scripts,
                   "train_rows": len(train_data), "val_rows": len(val_data),
                   "pair_groups": len(train_sampler.groups), "seed": config.seed,
                   "independent_run": f"single_trunk_{config.arm}"}
    (output / "slot_filter.json").write_text(json.dumps(slot_filter, indent=2) + "\n", encoding="utf-8")
    (output / "config.json").write_text(json.dumps(config.__dict__, indent=2) + "\n", encoding="utf-8")
    for epoch in range(start_epoch, config.epochs):
        train_sampler.set_epoch(epoch, batch_offset if epoch == start_epoch else 0)
        model.train()
        for batch_index, raw in enumerate(train_loader, start=batch_offset if epoch == start_epoch else 0):
            batch = move_batch(raw, device)
            selected = model_input(batch["features"], train_data.channels)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output_dict = model(selected)
                loss, parts = loss_fn(output_dict, batch["writer"], batch["attrs"],
                                      batch["script"], batch["character_id"], slot_mask,
                                      attr_mean, attr_scale)
            torch._assert(torch.isfinite(loss), "single-trunk loss is non-finite")
            loss.backward()
            if step == 0:
                grads = [p.grad for p in model.parameters()]
                torch._assert(torch.stack([g.float().square().sum() for g in grads]).sum() > 0,
                              "single-trunk smoke has no gradient")
            clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            batch_offset = batch_index + 1
            if step % config.log_every == 0 or step == 1:
                print(json.dumps({"arm": config.arm, "epoch": epoch, "step": step,
                                  "loss": float(loss.detach()),
                                  **{key: float(value) for key, value in parts.items()}}), flush=True)
            if step % config.checkpoint_every == 0:
                save(output / "latest.pt", model, optimizer, epoch, step, best, stale, history,
                     attr_mean, attr_scale, batch_offset)
        save(output / "latest.pt", model, optimizer, epoch, step, best, stale, history,
             attr_mean, attr_scale, 0)
        metrics = validate(model, val_loader, slot_mask, val_data, device)
        metrics["pair_2afc"] = evaluate_pairs(model, val_loader, slot_mask, val_data, device)
        metrics["sampled_pair_2afc"] = independent_pair_eval(
            model, val_data, device, config.seed + epoch, draws=1024)
        row = {"arm": config.arm, "epoch": epoch, "step": step, **metrics}
        history.append(row)
        improved = metrics["loss"] < best
        stale = 0 if improved else stale + 1
        best = min(best, metrics["loss"])
        save(output / "latest.pt", model, optimizer, epoch, step, best, stale, history,
             attr_mean, attr_scale, 0)
        if improved:
            save(output / "best.pt", model, optimizer, epoch, step, best, stale, history,
                 attr_mean, attr_scale, 0)
        batch_offset = 0
        print(json.dumps(row), flush=True)
        if stale >= config.patience:
            break
    result = {"arm": config.arm, "epochs": len(history), "steps": step,
              "best_val_loss": best, "history": history, "accepted_for_generator": False,
              "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
              "missing_acceptance": ["independent 2AFC", "character leakage probe"]}
    (Path(config.output) / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    train_data.close()
    val_data.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = Config.from_json(args.config)
    print(json.dumps(train(config), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
