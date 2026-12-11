"""Typed JSON configuration for streaming Fsoft distillation."""
from dataclasses import dataclass
from pathlib import Path
import json


@dataclass(frozen=True)
class Config:
    cache_dir: str
    out_dir: str
    size: int = 128
    base_channels: int = 32
    batch_size: int = 16
    warmup_rows: int = 20000
    epochs: int = 5
    lr: float = 3e-4
    weight_decay: float = 1e-2
    num_workers: int = 0
    save_every: int = 500
    seed: int = 0
    device: str = "cuda"
    compile_model: bool = False
    resume: str = ""
    max_rows: int = 0
    poll_seconds: float = 30.0
    progress_interval: int = 1


def load_config(path: str) -> Config:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not {"cache_dir", "out_dir"}.issubset(raw):
        raise KeyError("cache_dir and out_dir are required")
    cfg = Config(**raw)
    if cfg.size != 128 or cfg.base_channels < 8 or cfg.base_channels % 8:
        raise ValueError("size must be 128 and base_channels must be divisible by 8")
    if min(cfg.batch_size, cfg.epochs, cfg.warmup_rows, cfg.save_every, cfg.progress_interval) < 1:
        raise ValueError("batch_size, epochs, warmup_rows, save_every and progress_interval must be positive")
    if cfg.lr <= 0 or cfg.weight_decay < 0 or cfg.poll_seconds <= 0:
        raise ValueError("lr/poll_seconds must be positive and weight_decay nonnegative")
    if cfg.device != "cuda" and not cfg.device.startswith("cuda:"):
        raise ValueError("Fsoft is NVIDIA CUDA only")
    return cfg

