from __future__ import annotations

import torch
from torch.nn import functional as F


def flow_matching_loss(
    prediction: torch.Tensor,
    target_velocity: torch.Tensor,
    noisy_fields: torch.Tensor,
    clean_fields: torch.Tensor,
    t: torch.Tensor,
    mode: str,
    consistency_weight: float,
    sdf_ink_sign: int,
    sdf_margin: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    squared_error = (prediction.float() - target_velocity.float()).square()
    if mode == "f0":
        base = squared_error.mean()
        consistency = base.new_zeros(())
    else:
        skeleton = clean_fields[:, 1:2].float().clamp(0, 1)
        weight = 1 + 4 * skeleton
        base = (squared_error * weight).sum() / (weight.sum() * prediction.shape[1])
        active = (t < 0.3).float().view(-1, 1, 1, 1)
        clean_estimate = noisy_fields.float() - t[:, None, None, None] * prediction.float()
        uv_magnitude = clean_estimate[:, 2:4].square().sum(1, keepdim=True).add(1e-8).sqrt()
        orientation_outside = (uv_magnitude * (1 - skeleton)).mean()
        sdf = clean_estimate[:, 4:5]
        sdf_sign = (skeleton * F.relu(sdf_margin - sdf_ink_sign * sdf)).sum() / skeleton.sum().clamp_min(1)
        consistency = ((orientation_outside + sdf_sign) * active.mean())
    total = base + consistency_weight * consistency
    return total, {"base": base.detach(), "consistency": consistency.detach()}
