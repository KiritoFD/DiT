"""Synthetic CUDA shape and gradient smoke for Fsoft."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from tools.fsoft_distill.model import FSoftUNet, decode_fields
from tools.fsoft_distill.train import loss_of


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--base", type=int, default=8)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Fsoft smoke requires NVIDIA CUDA")
    model = FSoftUNet(args.base).to(device, memory_format=torch.channels_last)
    image = torch.rand(2, 1, args.size, args.size, device=device).contiguous(memory_format=torch.channels_last)
    target = torch.rand(2, 5, args.size, args.size, device=device)
    target[:, 1].gt_(0.8)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(image)
        decoded = decode_fields(logits)
        loss = loss_of(logits, target)
    torch._assert(logits.shape == target.shape, "Fsoft smoke shape mismatch")
    torch._assert(torch.isfinite(decoded).all() & torch.isfinite(loss), "Fsoft smoke non-finite")
    loss.backward()
    grad = torch.stack([p.grad.detach().norm() for p in model.parameters() if p.grad is not None])
    torch._assert(torch.isfinite(grad).all() & (grad > 0).any(), "Fsoft smoke gradient failure")
    print(f"FSoft smoke PASS shape={tuple(logits.shape)} loss={float(loss.detach().item()):.6f}", flush=True)


if __name__ == "__main__":
    main()

