"""Gradient-budget utilities for the S4 auxiliary G/T/B objective."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class GradientBudget:
    """Target auxiliary/base gradient ratio from the agile S4 schedule."""

    warmup_steps: int = 1_000
    ramp_end: int = 5_000
    target_ratio: float = 0.03

    def __post_init__(self) -> None:
        if not 0 < self.warmup_steps < self.ramp_end:
            raise ValueError("warmup_steps must be positive and below ramp_end")
        if not 0.0 < self.target_ratio <= 1.0:
            raise ValueError("target_ratio must be in (0, 1]")

    def ratio(self, step: int) -> float:
        if step < 0:
            raise ValueError("step must be nonnegative")
        if step < self.warmup_steps:
            return self.target_ratio * step / self.warmup_steps
        if step < self.ramp_end:
            start = self.target_ratio / 3.0
            return start + (self.target_ratio - start) * (
                step - self.warmup_steps
            ) / (self.ramp_end - self.warmup_steps)
        return self.target_ratio

    def apply(
        self,
        base_parameters: Iterable[nn.Parameter],
        route_parameters: Iterable[nn.Parameter],
        step: int,
    ) -> dict[str, Tensor]:
        """Scale route gradients to the measured ratio and return GPU diagnostics."""
        base = list(base_parameters)
        route = list(route_parameters)
        if not base or not route:
            raise ValueError("base and route parameter groups must be nonempty")
        base_grads = [p.grad for p in base]
        route_grads = [p.grad for p in route]
        if any(g is None for g in base_grads + route_grads):
            raise RuntimeError("GradientBudget requires gradients on every parameter")
        base_norm = torch.stack([g.float().square().sum() for g in base_grads]).sum().sqrt()
        route_norm = torch.stack([g.float().square().sum() for g in route_grads]).sum().sqrt()
        torch._assert_async(torch.isfinite(base_norm) & (base_norm > 0), "Invalid base gradient")
        torch._assert_async(torch.isfinite(route_norm) & (route_norm > 0), "Invalid route gradient")
        ratio = base_norm.new_tensor(self.ratio(step))
        scale = ratio * base_norm / route_norm.clamp_min(torch.finfo(route_norm.dtype).tiny)
        for grad in route_grads:
            grad.mul_(scale.to(grad.dtype))
        effective = scale * route_norm / base_norm
        return {
            "base_norm": base_norm.detach(),
            "route_norm": route_norm.detach(),
            "scale": scale.detach(),
            "ratio": effective.detach(),
        }


def assert_route_gradients(route_parameters: Iterable[nn.Parameter]) -> None:
    """Fail at the first auxiliary step if any route has no finite signal."""
    gradients = [p.grad for p in route_parameters]
    if not gradients or any(g is None for g in gradients):
        raise RuntimeError("S4 route parameter has no gradient")
    norm = torch.stack([g.float().square().sum() for g in gradients]).sum().sqrt()
    torch._assert_async(torch.isfinite(norm) & (norm > 0), "S4 route gradient is zero or non-finite")
