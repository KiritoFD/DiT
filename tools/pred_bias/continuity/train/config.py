from dataclasses import dataclass


@dataclass(frozen=True)
class Pilot:
    parent: str
    output: str
    origin: int
    horizon: int
    microbatch: int
    every: int
    samples: int
    gradient_ratio: float
