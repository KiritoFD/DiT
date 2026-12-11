"""Typed JSON contract for direct C2 memmap training."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    metadata: str
    output: str
    batch_size: int = 128
    epochs: int = 25
    patience: int = 5
    lr: float = 3e-4
    weight_decay: float = 1e-2
    num_workers: int = 0
    seed: int = 90
    log_every: int = 50
    device: str = "cuda"
    resume: str = ""


def load_config(path: str | Path) -> Config:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = {"metadata", "output"} - set(raw)
    if missing:
        raise KeyError(f"missing required config fields: {sorted(missing)}")
    config = Config(**raw)
    if config.device != "cuda" and not config.device.startswith("cuda:"):
        raise ValueError("C2 training is NVIDIA CUDA only")
    if config.epochs < 1 or config.epochs > 25:
        raise ValueError("C2 epoch budget must be in [1,25]")
    if config.batch_size < 1 or config.patience < 1 or config.lr <= 0 or config.weight_decay < 0:
        raise ValueError("batch_size, patience, lr and weight_decay are invalid")
    if config.num_workers < 0 or config.log_every < 1:
        raise ValueError("num_workers and log_every are invalid")
    return config
