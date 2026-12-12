from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    cache: str
    master: str
    output: str
    seed: int
    study: str
    steps: int
    batch_size: int
    lr: float
    weight_decay: float
    log_every: int
