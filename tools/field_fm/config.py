from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    metadata: str
    mode: str
    output: str
    max_steps: int = 10000
    batch_size: int = 64
    lr: float = 2e-4
    base_channels: int = 64
    consistency_weight: float = 0.05
    sdf_ink_sign: int = -1
    sdf_margin: float = 0.0
    num_workers: int = 0
    seed: int = 0
    checkpoint_every: int = 2500

    @classmethod
    def from_json(cls, path: str) -> "Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        config = cls(**raw)
        assert config.mode in ("f0", "f1")
        assert config.max_steps > 0
        assert config.batch_size > 0
        assert config.base_channels % 32 == 0
        assert config.checkpoint_every > 0
        return config
