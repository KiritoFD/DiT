"""Frozen writer CE with isolated RNG and a measured gradient budget."""
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class WriterConfig:
    classifier: str
    classifier_sha256: str
    classifier_bytes: int
    acceptance_report: str
    writer_script_mask: list
    origin: int = 110000
    every: int = 4
    batch: int = 8
    microbatch: int = 4
    seed: int = 90
    target_ratio: float = 0.03
    max_ratio: float = 0.05
    t_min: float = 0.2
    t_max: float = 0.5


def writer_losses(logits, writers, scripts, mask, valid_intra):
    global_ce = F.cross_entropy(logits.float(), writers, reduction="none")
    allowed = mask[scripts]
    intra_ce = F.cross_entropy(logits.float().masked_fill(~allowed, -torch.inf),
                              writers, reduction="none")
    intra_ce = intra_ce * (allowed.sum(1) > 1)
    return 0.25 * global_ce, 0.75 * intra_ce / max(valid_intra, 1), global_ce


def add_budgeted_gradient(parameters, gradients, ratio, maximum):
    base_sq = torch.stack([p.grad.float().square().sum() for p in parameters
                           if p.grad is not None]).sum()
    writer_sq = torch.stack([g.float().square().sum() for g in gradients
                             if g is not None]).sum()
    base_norm, writer_norm = base_sq.sqrt(), writer_sq.sqrt()
    torch._assert_async(torch.isfinite(base_norm) & (base_norm > 0), "Invalid base gradient")
    torch._assert_async(torch.isfinite(writer_norm) & (writer_norm > 1e-12),
                        "Invalid writer gradient")
    weight = min(ratio, maximum) * base_norm / writer_norm.clamp_min(1e-12)
    dot = torch.zeros_like(base_sq)
    with torch.no_grad():
        for p, grad in zip(parameters, gradients):
            if grad is None:
                continue
            if p.grad is None:
                p.grad = grad * weight
            else:
                dot.add_((p.grad.float() * grad.float()).sum())
                p.grad.add_(grad * weight)
    return dict(base_norm=base_norm.detach(), writer_norm=writer_norm.detach(),
                weight=weight.detach(), ratio=(weight * writer_norm / base_norm).detach(),
                cosine=(dot / (base_norm * writer_norm)).detach())


class WriterStyleObjective:
    def __init__(self, cfg, settings):
        from diffusers import AutoencoderKL
        from tools.writer_classifier.model import WriterClassifier

        self.cfg = WriterConfig(**settings)
        c = self.cfg
        assert 0 <= c.target_ratio <= c.max_ratio <= 0.05
        assert c.batch == 8 and c.every > 0 and c.microbatch > 0
        assert 0 <= c.t_min < c.t_max <= 1
        assert cfg.vae_scaling_factor == 0.17382337054525954
        assert cfg.vae_shift_factor == 1.227033472576295
        checkpoint = Path(c.classifier)
        marker = json.loads(checkpoint.with_suffix(checkpoint.suffix + ".done").read_text())
        assert marker["sha256"] == c.classifier_sha256
        assert marker["size"] == checkpoint.stat().st_size == c.classifier_bytes
        report = json.loads(Path(c.acceptance_report).read_text())
        assert report["accepted_for_generator"], "Classifier has not passed the frozen admission gate"
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert ck["writer_ids"] == list(range(8))
        self.classifier = WriterClassifier(num_writers=8, feature_dim=256)
        self.classifier.load_state_dict(ck["model"], strict=True)
        self.classifier.cuda().eval().requires_grad_(False).to(memory_format=torch.channels_last)
        self.vae = AutoencoderKL.from_pretrained(cfg.vae_path, local_files_only=True)
        self.vae.cuda().eval().requires_grad_(False).to(memory_format=torch.channels_last)
        self.mask = torch.tensor(c.writer_script_mask, device="cuda", dtype=torch.bool)
        assert self.mask.shape == (3, 8)
        assert self.mask.any(1).all()
        self.mask_rows = c.writer_script_mask
        self.sf, self.shift = cfg.vae_scaling_factor, cfg.vae_shift_factor
        self.last = {}

    def ratio(self, step):
        rel = max(step - self.cfg.origin, 0)
        if rel < 1000:
            return 0.01 * rel / 1000
        if rel < 5000:
            return 0.01 + (self.cfg.target_ratio - 0.01) * (rel - 1000) / 4000
        return self.cfg.target_ratio

    def backward(self, model, z, glyph, conditions, step):
        c = self.cfg
        ratio = self.ratio(step)
        if step % c.every or ratio == 0:
            return None
        writers, scripts = conditions
        cpu_w, cpu_s = writers.detach().cpu().tolist(), scripts.detach().cpu().tolist()
        selected = []
        for writer in range(8):
            choices = [i for i, value in enumerate(cpu_w)
                       if value == writer and 0 <= cpu_s[i] < 3 and self.mask_rows[cpu_s[i]][writer]]
            if writer == 1:
                preferred = (step // c.every) % 2
                matching = [i for i in choices if cpu_s[i] == preferred]
                choices = matching or choices
            if choices:
                selected.append(choices[(c.seed + step * 7919 + writer) % len(choices)])
        if not selected:
            raise ValueError("No valid non-null writer samples in the FM batch")
        n = len(selected)
        valid_intra = sum(sum(self.mask_rows[cpu_s[i]]) > 1 for i in selected)
        parameters = [p for p in model.parameters() if p.requires_grad]
        accumulated = [None] * len(parameters)
        global_total = 0.0
        with torch.random.fork_rng(devices=[z.device.index or 0]):
            for begin in range(0, n, c.microbatch):
                idx = torch.tensor(selected[begin:begin + c.microbatch], device=z.device)
                t = torch.rand(len(idx), device=z.device) * (c.t_max - c.t_min) + c.t_min
                noise = torch.randn_like(z[idx])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zt = z[idx] * (1 - t[:, None, None, None]) + noise * t[:, None, None, None]
                    velocity = model(zt, t * 1000, writers[idx], g=glyph[idx],
                                     y_script=scripts[idx], condition_dropped=True)
                    clean = zt - t[:, None, None, None] * velocity.float()
                    decoded = self.vae.decode(clean / self.sf + self.shift).sample
                    gray = decoded[:, :1] * 0.299 + decoded[:, 1:2] * 0.587 + decoded[:, 2:3] * 0.114
                    logits = self.classifier(gray)
                loss_global, loss_intra, ce = writer_losses(
                    logits, writers[idx], scripts[idx], self.mask, valid_intra)
                grads = torch.autograd.grad((loss_global.sum() / n + loss_intra.sum()),
                                            parameters, allow_unused=True)
                for i, grad in enumerate(grads):
                    if grad is not None:
                        grad = grad.float()
                        accumulated[i] = grad if accumulated[i] is None else accumulated[i] + grad
                global_total += float(ce.detach().sum())
        budget = add_budgeted_gradient(parameters, accumulated, ratio, c.max_ratio)
        self.last = {"step": step, "samples": n, "valid_intra": valid_intra,
                     "global_ce": global_total / n,
                     **{key: float(value) for key, value in budget.items()}}
        return self.last

    def checkpoint(self):
        return {"writer_style": {"config": self.cfg.__dict__, "last": self.last}}

    def restore(self, checkpoint):
        state = checkpoint.get("writer_style")
        if state is None:
            return
        assert state["config"] == self.cfg.__dict__
        self.last = state["last"]
