"""Preserve foreground ridges while discouraging bridges across whitespace."""

import torch
from torch.nn import functional as F
from src.eval.decoder import load_eval_vae
from tools.style_matrix.velocity_pair import PairBudget


def loss_terms(pred, gt):
    # Multiscale centres of strokes, computed only on the target.
    with torch.no_grad():
        ink = (gt > 0.5).float()
        core = ink
        ridge = torch.zeros_like(ink)
        for _ in range(16):
            eroded = -F.max_pool2d(-core, 3, 1, 1)
            ridge = torch.maximum(ridge, core - F.max_pool2d(eroded, 3, 1, 1))
            core = eroded
        ridge = torch.maximum(ridge, core)
        bg = 1 - F.max_pool2d(ink, 5, 1, 2)
    missing = (ridge * (1 - F.max_pool2d(pred, 3, 1, 1))).sum() / ridge.sum().clamp_min(1)
    extra = (pred * bg).sum() / ink.sum().clamp_min(1)
    return missing, extra


class StrokeBudget(PairBudget):
    def __init__(self, *args, pilot, cfg, **kwargs):
        super().__init__(*args, **kwargs)
        self.pilot = pilot
        self.cfg = cfg
        self.vae = (
            load_eval_vae("cuda", cfg["vae_path"]).requires_grad_(False).eval().to(memory_format=torch.channels_last)
        )

    def decode(self, z):
        rgb = self.vae.decode(z / self.cfg["vae_scaling_factor"] + self.cfg["vae_shift_factor"]).sample.float()
        return ((1 - rgb.mean(1, keepdim=True)) * 0.5).clamp(0, 1)

    def backward(self, model, z, g, w, s, batch, rows, fraction, micro, step):
        pair = super().backward(model, z, g, w, s, batch, rows, fraction, micro, step)
        opt = self.pilot
        if (step + 1) % opt.every:
            return pair
        with torch.random.fork_rng(devices=[z.device.index]), torch.autocast("cuda", dtype=torch.bfloat16):
            # Draw from the unpaired tail, leaving FM and pair RNG unchanged.
            target = z[-opt.samples :]
            t = torch.empty((opt.samples, 1, 1, 1), device=z.device).uniform_(0.2, 0.45)
            xt = (1 - t) * target + t * torch.randn_like(target)
            with torch.no_grad():
                gt = self.decode(target)
            net = model._orig_mod
            v = net(
                xt,
                t.flatten() * 1000,
                w[-opt.samples :],
                g=g[-opt.samples :],
                y_script=s[-opt.samples :],
                condition_dropped=True,
            )
            pred = self.decode(xt - t * v.float())
            missing, extra = loss_terms(pred, gt)
            loss = missing + extra
        params = [p for p in net.parameters() if p.requires_grad and p.grad is not None]
        delta = torch.autograd.grad(loss, params)
        base = torch.stack(torch._foreach_norm([p.grad for p in params])).norm()
        norm = torch.stack(torch._foreach_norm(delta)).norm()
        scale = opt.gradient_ratio * base / norm.clamp_min(1e-8)
        torch._foreach_add_([p.grad for p in params], torch._foreach_mul(delta, scale))
        if (step + 1) % 10 == 0:
            values = torch.stack([missing, extra, norm, scale * norm / base.clamp_min(1e-8)]).detach().tolist()
            assert values[2] > 0 and abs(values[3] - opt.gradient_ratio) < 1e-5, values
            self.state["continuity"] = dict(zip(["missing", "extra", "grad", "ratio"], values))
        return pair
