"""One matched CNN trunk for image, T-only, and full-field inputs."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        groups = min(16, cout // 4)
        while cout % groups:
            groups -= 1
        self.layers = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(groups, cout), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(groups, cout), nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SingleTrunkCritic(nn.Module):
    def __init__(self, num_writers: int, dim: int = 128, width: int = 64):
        super().__init__()
        if num_writers < 2:
            raise ValueError("single-trunk classifier needs >=2 writers")
        self.writer_head = nn.Sequential(nn.Linear(width * 16, dim), nn.SiLU(), nn.Linear(dim, num_writers))
        self.attr_head = nn.Sequential(nn.Linear(width * 16, dim), nn.SiLU(), nn.Linear(dim, 24))
        # All arms use one fixed five-channel input so parameter counts match exactly.
        self.stem = nn.Conv2d(5, width, 3, padding=1)
        self.blocks = nn.ModuleList([Block(width, width, 1), Block(width, width * 2, 2),
                                     Block(width * 2, width * 4, 2), Block(width * 4, width * 8, 2)])

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 4 or x.shape[1:] != (5, 128, 128):
            raise ValueError(f"input must be [B,5,128,128], got {tuple(x.shape)}")
        x = x.to(dtype=self.stem.weight.dtype)
        h = self.stem(x)
        for block in self.blocks:
            h = block(h)
        pooled = torch.cat((h.float().mean((2, 3)), h.float().amax((2, 3))), dim=1)
        return {"writer_logits": self.writer_head(pooled), "attrs": self.attr_head(pooled),
                "embedding": F.normalize(pooled, dim=1)}


def loss_fn(output: dict[str, torch.Tensor], writer: torch.Tensor, attrs: torch.Tensor,
            script: torch.Tensor, char: torch.Tensor,
            slot_mask: torch.Tensor, attr_mean: torch.Tensor,
            attr_scale: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    allowed = slot_mask[script]
    torch._assert(allowed.gather(1, writer[:, None]).all(), "target writer is not allowed for script")
    ce = F.cross_entropy(output["writer_logits"].float().masked_fill(~allowed, -torch.inf), writer)
    attr = F.smooth_l1_loss(output["attrs"].float(),
                            (attrs.float() - attr_mean) / attr_scale)
    logits = output["writer_logits"].float()
    same = char[:, None].eq(char[None, :]) & script[:, None].eq(script[None, :])
    different = writer[:, None].ne(writer[None, :])
    pairs = same & different
    rival = logits.gather(1, writer[None, :].expand(len(writer), -1)).masked_fill(~pairs, -torch.inf).max(1).values
    valid = pairs.any(1)
    positive = logits.gather(1, writer[:, None]).squeeze(1)
    rank = F.softplus(0.3 + rival - positive).masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
    return ce + 0.25 * attr + 0.2 * rank, {"ce": ce.detach(), "attr": attr.detach(), "rank": rank.detach()}
