"""Typed run configuration for the three matched input arms."""
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Config:
    metadata: str
    arm: str
    output: str
    batch_size: int = 64
    epochs: int = 20
    patience: int = 5
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    num_workers: int = 4
    seed: int = 90
    log_every: int = 100
    checkpoint_every: int = 500
    device: str = "cuda"
    resume: str = ""

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        if not {"metadata", "arm", "output"}.issubset(values):
            raise KeyError("metadata, arm and output are required")
        config = cls(**values)
        if config.arm not in ("M_img", "M_T", "M_full"):
            raise ValueError(f"unsupported arm: {config.arm}")
        if config.device != "cuda" and not config.device.startswith("cuda:"):
            raise ValueError("single-trunk training requires CUDA")
        if config.epochs != 20:
            raise ValueError("Wave2 arms use exactly 20 configured epochs")
        if min(config.batch_size, config.patience, config.log_every, config.checkpoint_every) < 1:
            raise ValueError("batch_size, patience, log_every and checkpoint_every must be positive")
        if config.num_workers < 0 or config.learning_rate <= 0 or config.weight_decay < 0:
            raise ValueError("num_workers, learning_rate or weight_decay invalid")
        return config
