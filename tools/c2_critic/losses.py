"""C2 branch losses with explicit script-slot masking."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def masked_slot_ce(
    logits: torch.Tensor,
    target: torch.Tensor,
    script: torch.Tensor,
    slot_mask: torch.Tensor,
) -> torch.Tensor:
    allowed = slot_mask.index_select(0, script)
    torch._assert(allowed.gather(1, target[:, None]).all(),
                  "target writer is not enabled for its script")
    return F.cross_entropy(logits.float().masked_fill(~allowed, -torch.inf), target)


def pair_rank(
    logits: torch.Tensor,
    target: torch.Tensor,
    script: torch.Tensor,
    character: torch.Tensor,
    margin: float = 0.3,
) -> torch.Tensor:
    """Use same-batch same-character rival pairs when metadata is present."""
    same = character[:, None].eq(character[None, :])
    same &= script[:, None].eq(script[None, :])
    different = target[:, None].ne(target[None, :])
    pairs = same & different
    positive = logits.gather(1, target[:, None]).squeeze(1)
    rival_logits = logits.float().T.index_select(0, target)
    rival = rival_logits.masked_fill(~pairs, -torch.inf).max(1).values
    valid = pairs.any(1)
    per_sample = F.softplus(margin + rival - positive)
    count = valid.sum().clamp_min(1)
    return per_sample.masked_fill(~valid, 0).sum() / count


def c2_loss(
    outputs: dict[str, dict[str, torch.Tensor]],
    target: torch.Tensor,
    script: torch.Tensor,
    attrs: torch.Tensor,
    slot_mask: torch.Tensor,
    attr_mean: torch.Tensor,
    attr_scale: torch.Tensor,
    character: torch.Tensor,
    rank_weight: float = 0.2,
    attr_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    parts: dict[str, torch.Tensor] = {}
    total = target.float().sum() * 0
    for key in ("G", "T", "B"):
        branch = outputs[key]
        ce = masked_slot_ce(branch["slot_logits"], target, script, slot_mask)
        target_attrs = (attrs.float() - attr_mean) / attr_scale
        huber = F.smooth_l1_loss(branch["attr"].float(), target_attrs)
        rank = pair_rank(branch["slot_logits"], target, script, character)
        parts[f"{key}_ce"] = ce
        parts[f"{key}_attr"] = huber
        parts[f"{key}_rank"] = rank
        total = total + ce + attr_weight * huber + rank_weight * rank
    return total / 3, parts
