"""Stream Fsoft training from the canonical geometry memmap cache."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from tools.fsoft_distill.config import Config, load_config
from tools.fsoft_distill.data import GeometryDataset
from tools.fsoft_distill.model import FSoftUNet


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def save_checkpoint(path: Path, model, optimizer, cfg, *, step, epoch, phase,
                    batch_position, epoch_rows, samples_seen, last_loss) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    state = model._orig_mod.state_dict() if hasattr(model, "_orig_mod") else model.state_dict()
    torch.save({"model": state, "optimizer": optimizer.state_dict(), "step": step,
                "epoch": epoch, "phase": phase, "batch_position": batch_position,
                "epoch_rows": epoch_rows, "samples_seen": samples_seen, "last_loss": last_loss,
                "rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state_all(),
                "python_rng_state": random.getstate(), "numpy_rng_state": np.random.get_state(),
                "config": cfg.__dict__}, tmp)
    os.replace(tmp, path)


def emit_status(path: Path, log, status: dict) -> None:
    status = {**status, "updated_at": datetime.now(timezone.utc).isoformat()}
    atomic_json(path, status)
    line = json.dumps(status, ensure_ascii=False)
    print(line, flush=True)
    log.write(line + "\n")


def loss_of(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if logits.shape != target.shape or target.shape[1] != 5:
        raise ValueError(f"Fsoft shape mismatch: {logits.shape} != {target.shape}")
    binary = F.binary_cross_entropy_with_logits(logits[:, :2], target[:, :2])
    fields = logits[:, 2:].tanh()
    regression = F.smooth_l1_loss(fields, target[:, 2:])
    weighted = ((fields - target[:, 2:]).abs() * (1.0 + 4.0 * target[:, 1:2])).mean()
    return binary + regression + weighted


def make_order(rows: np.ndarray, seed: int) -> list[int]:
    return np.random.default_rng(seed).permutation(rows).astype(np.int64).tolist()


def train(cfg: Config) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("Fsoft requires NVIDIA CUDA")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    device = torch.device(cfg.device)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    status_path, heartbeat_path, log_path = out / "status.json", out / "heartbeat.json", out / "train.log"
    dataset = GeometryDataset(cfg.cache_dir, cfg.size)
    if cfg.max_rows:
        dataset.train_rows = dataset.train_rows[:cfg.max_rows]
        dataset.refresh()
    model = FSoftUNet(cfg.base_channels).to(device=device, memory_format=torch.channels_last)
    if cfg.compile_model:
        model = torch.compile(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay, fused=True)
    step = epoch = samples_seen = batch_position = 0
    phase, epoch_rows, last_loss = "stream", [], float("nan")
    if cfg.resume:
        state = torch.load(cfg.resume, map_location=device, weights_only=False)
        bare_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        bare_model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, epoch = int(state["step"]), int(state["epoch"])
        samples_seen, phase = int(state["samples_seen"]), state["phase"]
        batch_position, epoch_rows = int(state["batch_position"]), state["epoch_rows"]
        last_loss = float(state["last_loss"])
        torch.set_rng_state(state["rng_state"].cpu())
        torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda_rng_state"]])
        random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"])

    log = log_path.open("a", encoding="utf-8", buffering=1)
    started = time.monotonic()
    total_rows, train_rows = dataset.fields.shape[0], len(dataset.train_rows)
    ready = dataset.refresh()
    status = {"status": "waiting_for_warmup", "phase": phase, "cache_dir": str(dataset.root),
              "ready_rows": ready, "total_rows": total_rows, "train_rows": train_rows,
              "complete": dataset.completed, "step": step, "epoch": epoch,
              "checkpoint": str(out / "latest.pt"), "log": str(log_path)}
    emit_status(status_path, log, status)
    while ready < min(cfg.warmup_rows, train_rows) and not dataset.completed:
        time.sleep(cfg.poll_seconds)
        ready = dataset.refresh()
        emit_status(status_path, log, {**status, "ready_rows": ready,
                     "complete": dataset.completed, "status": "waiting_for_warmup"})
    if not ready:
        raise RuntimeError("no valid train rows are ready")

    while True:
        ready = dataset.refresh()
        if dataset.completed and phase == "stream":
            phase, epoch, epoch_rows, batch_position = "full", 0, [], 0
            emit_status(status_path, log, {**status, "status": "full_cache_training",
                         "phase": phase, "ready_rows": ready, "complete": True,
                         "step": step, "epoch": epoch})
        if phase == "full" and epoch >= cfg.epochs:
            break
        if not ready:
            time.sleep(cfg.poll_seconds)
            continue
        if not epoch_rows:
            epoch_rows = make_order(dataset.ready.copy(), cfg.seed + step + epoch)
            batch_position = 0
        elif phase == "stream":
            seen = set(epoch_rows)
            new_rows = [int(row) for row in dataset.ready if int(row) not in seen]
            epoch_rows.extend(new_rows)
        dataset.set_rows(np.asarray(epoch_rows, dtype=np.int64))
        dataset_length = len(dataset)
        loader = DataLoader(Subset(dataset, list(range(batch_position, dataset_length))),
                            batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
                            pin_memory=True, drop_last=False)
        model.train()
        epoch_started = time.monotonic()
        for local_batch, (images, targets) in enumerate(loader):
            images = images.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = loss_of(model(images), targets)
            torch._assert(torch.isfinite(loss), "Fsoft loss is non-finite")
            loss.backward()
            grads = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
            grad_norms = torch.stack(grads)
            torch._assert(torch.isfinite(grad_norms).all() & (grad_norms > 0).any(),
                          "Fsoft gradients are missing, zero, or non-finite")
            optimizer.step()
            step += 1
            batch_position = min(batch_position + int(images.shape[0]), dataset_length)
            samples_seen += int(images.shape[0])
            last_loss = float(loss.detach().item())
            elapsed = max(time.monotonic() - started, 1e-6)
            if step % cfg.progress_interval == 0:
                event = {"status": "training", "phase": phase, "step": step, "epoch": epoch,
                         "loss": last_loss, "ready_rows": ready, "total_rows": total_rows,
                         "throughput_samples_s": samples_seen / elapsed, "complete": dataset.completed}
                emit_status(status_path, log, event)
                atomic_json(heartbeat_path, {"step": step, "epoch": epoch,
                            "updated_at": datetime.now(timezone.utc).isoformat()})
            if step % cfg.save_every == 0:
                save_checkpoint(out / "latest.pt", model, optimizer, cfg, step=step, epoch=epoch,
                                phase=phase, batch_position=batch_position, epoch_rows=epoch_rows,
                                samples_seen=samples_seen, last_loss=last_loss)
        ready = dataset.refresh()
        if phase == "stream" and not dataset.completed:
            seen = set(epoch_rows)
            new_rows = [int(row) for row in dataset.ready if int(row) not in seen]
            epoch_rows.extend(new_rows)
            batch_position = min(batch_position, len(epoch_rows))
            if not new_rows:
                status = {"status": "waiting_for_rows", "phase": phase, "step": step,
                          "epoch": epoch, "ready_rows": ready, "total_rows": total_rows,
                          "complete": False, "checkpoint": str(out / "latest.pt"),
                          "log": str(log_path)}
                emit_status(status_path, log, status)
                time.sleep(cfg.poll_seconds)
            continue
        epoch += 1
        batch_position, epoch_rows = 0, []
        event = {"status": "epoch_complete", "phase": phase, "step": step,
                 "epoch": epoch, "loss": last_loss, "ready_rows": ready,
                 "total_rows": total_rows, "complete": dataset.completed,
                 "epoch_seconds": time.monotonic() - epoch_started}
        emit_status(status_path, log, event)
        save_checkpoint(out / "latest.pt", model, optimizer, cfg, step=step, epoch=epoch,
                        phase=phase, batch_position=0, epoch_rows=[], samples_seen=samples_seen,
                        last_loss=last_loss)
    final = {"status": "complete", "phase": phase, "step": step, "epoch": epoch,
             "loss": last_loss, "ready_rows": ready, "total_rows": total_rows,
             "complete": dataset.completed, "checkpoint": str(out / "latest.pt"),
             "log": str(log_path)}
    emit_status(status_path, log, final)
    log.close()
    return final


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(train(load_config(args.config)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
