"""Independent three-route low-rank adapters for the S4 G/T/B path.

The bank is deliberately separate from :class:`LatentUNet`: callers can add it
at selected U-Net blocks without changing existing checkpoint keys.  Every
adapter is zero initialised at its output, so attaching a fresh bank preserves
the parent velocity exactly at step zero.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

ROUTES = ("G", "T", "B")


class LowRankRouteAdapter(nn.Module):
    """A 1x1 low-rank residual with an optional route condition.

    ``up`` is zero initialised.  The branch therefore contributes an exact zero
    tensor before training while still exposing a nonzero gradient on ``up``.
    """

    def __init__(self, channels: int, cond_dim: int, rank: int) -> None:
        super().__init__()
        if channels < 1 or cond_dim < 1 or rank < 1:
            raise ValueError("channels, cond_dim and rank must be positive")
        self.channels = channels
        self.cond_dim = cond_dim
        self.rank = rank
        self.down = nn.Conv2d(channels, rank, kernel_size=1, bias=False)
        self.up = nn.Conv2d(rank, channels, kernel_size=1, bias=False)
        self.condition = nn.Linear(cond_dim, rank, bias=False)
        nn.init.orthogonal_(self.down.weight)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.condition.weight)

    def forward(self, h: Tensor, condition: Tensor, gate: Tensor) -> Tensor:
        if h.ndim != 4 or h.shape[1] != self.channels:
            raise ValueError(f"Expected h [B,{self.channels},H,W], got {tuple(h.shape)}")
        if condition.shape != (h.shape[0], self.cond_dim):
            raise ValueError(
                f"Expected condition [B,{self.cond_dim}], got {tuple(condition.shape)}"
            )
        if gate.shape != (h.shape[0],):
            raise ValueError(f"Expected gate [B], got {tuple(gate.shape)}")
        z = self.down(h) + self.condition(condition).to(h.dtype)[:, :, None, None]
        return self.up(z) * gate.to(h.dtype)[:, None, None, None]


class _LayerRoutes(nn.Module):
    def __init__(self, channels: int, cond_dim: int, rank: int) -> None:
        super().__init__()
        self.channels = channels
        self.routes = nn.ModuleDict(
            {route: LowRankRouteAdapter(channels, cond_dim, rank) for route in ROUTES}
        )


@dataclass(frozen=True)
class RouteWindow:
    low: float
    high: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.low < self.high <= 1.0:
            raise ValueError(f"Invalid time window [{self.low}, {self.high}]")


class TimeWindowSchedule:
    """Hard temporal windows used by the first 10k-step S4 warm start."""

    def __init__(
        self,
        windows: Mapping[str, RouteWindow] | None = None,
        lock_steps: int = 10_000,
    ) -> None:
        self.windows = dict(
            windows
            if windows is not None
            else {
                "G": RouteWindow(0.45, 0.85),
                "T": RouteWindow(0.25, 0.70),
                "B": RouteWindow(0.10, 0.45),
            }
        )
        if set(self.windows) != set(ROUTES):
            raise ValueError(f"windows must contain exactly {ROUTES}")
        if lock_steps < 0:
            raise ValueError("lock_steps must be nonnegative")
        self.lock_steps = int(lock_steps)

    def gates(self, t: Tensor, step: int) -> dict[str, Tensor]:
        if t.ndim != 1:
            raise ValueError(f"Expected t [B], got {tuple(t.shape)}")
        if step < 0:
            raise ValueError("step must be nonnegative")
        t_float = t.float()
        return {
            route: ((t_float >= window.low) & (t_float <= window.high)).to(t.dtype)
            for route, window in self.windows.items()
        }

    def lr_scale(self, step: int) -> float:
        if step < 0:
            raise ValueError("step must be nonnegative")
        return 0.1 if step >= self.lock_steps else 1.0


class S4RouteBank(nn.Module):
    """Three independent G/T/B banks registered at named hidden layers."""

    def __init__(
        self,
        layer_channels: Mapping[str, int],
        cond_dim: int,
        rank: int = 8,
        schedule: TimeWindowSchedule | None = None,
    ) -> None:
        super().__init__()
        if not layer_channels:
            raise ValueError("layer_channels cannot be empty")
        self.layer_names = tuple(layer_channels)
        self._layer_index = {name: i for i, name in enumerate(self.layer_names)}
        if len(self._layer_index) != len(self.layer_names):
            raise ValueError("layer names must be unique")
        self.layers = nn.ModuleList(
            [_LayerRoutes(layer_channels[name], cond_dim, rank) for name in self.layer_names]
        )
        self.schedule = schedule if schedule is not None else TimeWindowSchedule()
        self.cond_dim = cond_dim
        self.rank = rank

    def forward(
        self,
        h: Tensor,
        t: Tensor,
        conditions: Mapping[str, Tensor],
        layer: str,
        step: int,
    ) -> Tensor:
        if layer not in self._layer_index:
            raise KeyError(f"Unknown S4 route layer: {layer}")
        if set(conditions) != set(ROUTES):
            raise ValueError(f"conditions must contain exactly {ROUTES}")
        item = self.layers[self._layer_index[layer]]
        if h.shape[1] != item.channels:
            raise ValueError(f"Layer {layer} expects {item.channels} channels, got {h.shape[1]}")
        gates = self.schedule.gates(t, step)
        delta = h.new_zeros(h.shape)
        for route in ROUTES:
            delta = delta + item.routes[route](h, conditions[route], gates[route])
        return h + delta

    def route_delta(
        self,
        h: Tensor,
        t: Tensor,
        conditions: Mapping[str, Tensor],
        layer: str,
        step: int,
    ) -> dict[str, Tensor]:
        """Return per-route deltas for RMS diagnostics without changing ``h``."""
        if layer not in self._layer_index:
            raise KeyError(f"Unknown S4 route layer: {layer}")
        if set(conditions) != set(ROUTES):
            raise ValueError(f"conditions must contain exactly {ROUTES}")
        item = self.layers[self._layer_index[layer]]
        gates = self.schedule.gates(t, step)
        return {
            route: item.routes[route](h, conditions[route], gates[route])
            for route in ROUTES
        }


def optimizer_groups(
    base_parameters: Sequence[nn.Parameter],
    route_bank: S4RouteBank,
    learning_rate: float,
    route_lr_scale: float = 2.0,
) -> list[dict[str, object]]:
    """Create the base and independently accelerated route optimizer groups."""
    if learning_rate <= 0.0 or route_lr_scale <= 0.0:
        raise ValueError("learning_rate and route_lr_scale must be positive")
    base = list(base_parameters)
    route = list(route_bank.parameters())
    if not base or not route:
        raise ValueError("base and route parameter groups must be nonempty")
    return [
        {"params": base, "lr": float(learning_rate)},
        {"params": route, "lr": float(learning_rate) * float(route_lr_scale)},
    ]
