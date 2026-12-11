"""Small fully convolutional Fsoft student."""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(8, cout), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(8, cout), nn.SiLU(),
        )
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class FSoftUNet(nn.Module):
    """Predict logits for I/S and bounded U/V/D fields at input resolution."""
    def __init__(self, base_channels: int = 32, out_channels: int = 5):
        super().__init__()
        if out_channels != 5:
            raise ValueError("Fsoft output is fixed to [I,S,U,V,D]")
        b = base_channels
        self.e1 = Block(1, b)
        self.e2 = Block(b, 2 * b)
        self.e3 = Block(2 * b, 4 * b)
        self.e4 = Block(4 * b, 8 * b)
        self.pool = nn.AvgPool2d(2)
        self.u3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, stride=2)
        self.d3 = Block(8 * b, 4 * b)
        self.u2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, stride=2)
        self.d2 = Block(4 * b, 2 * b)
        self.u1 = nn.ConvTranspose2d(2 * b, b, 2, stride=2)
        self.d1 = Block(2 * b, b)
        self.out = nn.Conv2d(b, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        d3 = self.d3(torch.cat((self.u3(e4), e3), dim=1))
        d2 = self.d2(torch.cat((self.u2(d3), e2), dim=1))
        d1 = self.d1(torch.cat((self.u1(d2), e1), dim=1))
        return self.out(d1)


def decode_fields(logits: torch.Tensor) -> torch.Tensor:
    """Map student logits to target range, preserving gradient flow."""
    return torch.cat((logits[:, :2].sigmoid(), logits[:, 2:].tanh()), dim=1)

