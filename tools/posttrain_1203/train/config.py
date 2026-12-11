"""Only the experimental objective and parent/run paths live here."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    spec: str
    resume: str
    run: str
    stop: int
    foreground_cache: str
    foreground_strength: float
    arm: str
