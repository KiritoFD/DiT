"""Frozen classifier recipe and atomic experiment records."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path


@dataclass
class Config:
    manifest_dir: str
    output: str
    batch: int = 128
    microbatch: int = 64
    epochs: int = 40
    warmup_epochs: int = 2
    lr: float = 3e-4
    min_lr: float = 3e-6
    weight_decay: float = .01
    rank_weight: float = .2
    rank_margin: float = .2
    feature_dim: int = 256
    num_writers: int = 8
    seed: int = 90
    workers: int = 8
    early_stopping: int = 8
    log_every: int = 10
    min_writer_examples: int = 8
    steps_per_epoch: int = 0
    vae_probability: float = .25
    require_vae_augmentation: bool = True
    resume: str = ""
    external_validation: str = ""

    def validate(self):
        assert self.num_writers == 8
        assert self.batch % self.microbatch == 0 and self.microbatch % 8 == 0
        assert self.epochs > self.warmup_epochs >= 0
        assert 0 < self.min_lr <= self.lr
        assert self.rank_weight >= 0 and 0 <= self.vae_probability <= 1
        assert self.workers >= 0 and self.early_stopping > 0
        assert self.min_writer_examples > 0


def load_config(path):
    cfg = Config(**json.loads(Path(path).read_text(encoding="utf-8")))
    cfg.validate()
    return cfg


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def publish_checkpoint(path, state):
    import torch
    path = Path(path)
    temp = path.with_suffix(".pt.tmp")
    torch.save(state, temp)
    temp.replace(path)
    write_json(path.with_suffix(".pt.done"), {
        "sha256": sha256(path), "size": path.stat().st_size,
        "epoch": state["epoch"], "step": state["step"], "atomic": True,
    })


def recipe(cfg):
    return asdict(cfg)
