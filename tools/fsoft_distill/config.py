"""Typed JSON configuration for the Fsoft distillation runner."""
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
    epochs: int = 5
    lr: float = 3e-4
    weight_decay: float = 1e-2
    num_workers: int = 0
    log_every: int = 50
    save_every: int = 1
    seed: int = 0
    device: str = "cuda"
    amp_dtype: str = "bfloat16"
    compile_model: bool = False
    resume: str = ""
    max_rows: int = 0


def load_config(path: str) -> Config:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"cache_dir", "out_dir"}
    missing = required.difference(raw)
    if missing:
        raise KeyError(f"missing required config fields: {sorted(missing)}")
    cfg = Config(**raw)
    if cfg.size < 32 or cfg.size % 16:
        raise ValueError("size must be at least 32 and divisible by 16")
    if cfg.base_channels < 8 or cfg.base_channels % 8:
        raise ValueError("base_channels must be divisible by 8")
    if cfg.batch_size < 1 or cfg.epochs < 1 or cfg.lr <= 0 or cfg.weight_decay < 0:
        raise ValueError("batch_size, epochs and lr must be positive")
    if cfg.device != "cuda" and not cfg.device.startswith("cuda:"):
        raise ValueError("Fsoft is NVIDIA CUDA only")
    if cfg.amp_dtype != "bfloat16":
        raise ValueError("only bfloat16 autocast is supported")
    return cfg

