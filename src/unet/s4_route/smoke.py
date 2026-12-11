"""Fast smoke check for the isolated S4 route bank.

Run from the repository root:
    python -m src.unet.s4_route.smoke
"""
from __future__ import annotations

import torch
from torch import nn

from . import GradientBudget, S4RouteBank, assert_route_gradients


def run(device: str) -> dict[str, float | str]:
    torch.manual_seed(7)
    dev = torch.device(device)
    bank = S4RouteBank({"enc": 8, "mid": 8, "dec": 8}, cond_dim=6, rank=2).to(dev)
    h = torch.randn(4, 8, 8, 8, device=dev)
    t = torch.tensor([0.20, 0.35, 0.60, 0.80], device=dev)
    conditions = {route: torch.randn(4, 6, device=dev) for route in ("G", "T", "B")}
    with torch.no_grad():
        initial = bank(h, t, conditions, "mid", step=0)
    assert torch.equal(initial, h), "zero-initialized route bank changed the parent output"
    gates = bank.schedule.gates(t, step=4)
    assert gates["G"].tolist() == [0, 0, 1, 1]
    assert gates["T"].tolist() == [0, 1, 1, 0]
    assert gates["B"].tolist() == [1, 1, 0, 0]
    parent = nn.Parameter(torch.tensor(1.0, device=dev))
    output = bank(h * parent, t, conditions, "mid", step=4)
    loss = output.square().mean()
    up_parameters = [bank.layers[1].routes[r].up.weight for r in ("G", "T", "B")]
    gradients = torch.autograd.grad(loss, [parent, *up_parameters], retain_graph=True)
    parent.grad = gradients[0]
    for parameter, grad in zip(up_parameters, gradients[1:]):
        parameter.grad = grad
    assert_route_gradients(up_parameters)
    diagnostics = GradientBudget().apply([parent], up_parameters, step=4)
    assert torch.isfinite(diagnostics["ratio"]).item()
    return {"device": str(dev), "initial_max_abs": float((initial - h).abs().max()),
            "budget_ratio": float(diagnostics["ratio"])}


def main() -> None:
    print(run("cuda" if torch.cuda.is_available() else "cpu"))


if __name__ == "__main__":
    main()

