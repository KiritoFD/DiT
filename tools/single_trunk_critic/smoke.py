"""CPU smoke for input-arm contracts, matched trunk size, and finite gradients."""
import torch

from tools.single_trunk_critic.data import INPUT_CHANNELS
from tools.single_trunk_critic.model import SingleTrunkCritic
from tools.single_trunk_critic.train import loss_fn


def main() -> None:
    torch.manual_seed(90)
    models = [SingleTrunkCritic(7) for _ in INPUT_CHANNELS]
    counts = {sum(parameter.numel() for parameter in model.parameters()) for model in models}
    assert len(counts) == 1, counts
    mask = torch.ones(2, 7, dtype=torch.bool)
    attrs = torch.randn(4, 24)
    writer = torch.tensor([0, 1, 3, 4])
    script = torch.tensor([0, 0, 1, 1])
    character = torch.tensor([12, 12, 18, 18])
    for model, channels in zip(models, INPUT_CHANNELS.values()):
        raw = torch.randn(4, len(channels), 128, 128)
        selected = torch.zeros(4, 5, 128, 128)
        selected[:, list(channels)] = raw
        model.zero_grad(set_to_none=True)
        output = model(selected)
        loss, _ = loss_fn(output, writer, attrs, script, character, mask,
                          torch.zeros(24), torch.ones(24))
        loss.backward()
        assert torch.isfinite(loss)
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters())
    print({"status": "PASS", "arms": list(INPUT_CHANNELS), "parameter_count": counts.pop()})


if __name__ == "__main__":
    main()
