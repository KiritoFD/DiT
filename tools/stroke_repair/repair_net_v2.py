"""Train a detector-and-correction RepairNet on mixed local supervision."""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.stroke_repair.repair_net import DoubleConv, build_fields, degrade, resolve_path


class RepairNetV2(torch.nn.Module):
    def __init__(self, channels=(24, 48, 96, 192)):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.down1 = DoubleConv(4, c1)
        self.down2 = DoubleConv(c1, c2)
        self.down3 = DoubleConv(c2, c3)
        self.down4 = DoubleConv(c3, c4)
        self.up3 = DoubleConv(c3 + c4, c3)
        self.up2 = DoubleConv(c2 + c3, c2)
        self.up1 = DoubleConv(c1 + c2, c1)
        self.out = torch.nn.Conv2d(c1, 3, 1)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)

    def forward(self, x):
        a = self.down1(x)
        b = self.down2(F.max_pool2d(a, 2))
        c = self.down3(F.max_pool2d(b, 2))
        d = self.down4(F.max_pool2d(c, 2))
        u = self.up3(torch.cat((F.interpolate(d, size=c.shape[-2:], mode="bilinear", align_corners=False), c), 1))
        u = self.up2(torch.cat((F.interpolate(u, size=b.shape[-2:], mode="bilinear", align_corners=False), b), 1))
        return self.out(self.up1(torch.cat((F.interpolate(u, size=a.shape[-2:], mode="bilinear", align_corners=False), a), 1)))


def build_features(ink):
    ink = np.asarray(ink, dtype=np.float32)
    fields, reason, _ = build_fields(np.clip(1 - ink, 0, 1))
    if reason:
        fields = np.stack((ink, np.zeros_like(ink), np.zeros_like(ink), np.zeros_like(ink)))
    return np.stack((ink, fields[1], fields[2], fields[3])).astype(np.float32)


def correction(output):
    return torch.sigmoid(output[:, 1:2]) - torch.sigmoid(output[:, 2:3])


def repair_image_v2(model, gray, device="cuda", threshold=0.7):
    source = 1 - np.asarray(gray, dtype=np.float32) / 255
    features = torch.from_numpy(build_features(source))[None].to(device)
    with torch.inference_mode(), torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        output = model(features)
        active = output[:, :1].float().sigmoid() >= threshold
        repaired = (torch.from_numpy(source)[None, None].to(device) + correction(output).float()).clamp(0, 1)
        candidate = ((1 - repaired[0, 0]) * 255).round().byte().cpu().numpy()
        active = active[0, 0].cpu().numpy()
    result = np.asarray(gray, dtype=np.uint8).copy()
    result[active] = candidate[active]
    return result


def losses(output, source, target, defect):
    detector = output[:, :1]
    positive = defect.sum()
    negative = defect.numel() - positive
    pos_weight = (negative / positive.clamp_min(1)).clamp(1, 25)
    detection = F.binary_cross_entropy_with_logits(detector, defect, pos_weight=pos_weight)
    delta = correction(output)
    repaired = (source + delta).clamp(0, 1)
    local = ((repaired - target).abs() * defect).sum() / defect.sum().clamp_min(1)
    outside = (delta.abs() * (1 - defect)).mean()
    sobel_x = delta.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])[None, None] / 8
    dx = F.conv2d(F.pad(repaired - target, (1, 1, 1, 1), mode="replicate"), sobel_x)
    dy = F.conv2d(F.pad(repaired - target, (1, 1, 1, 1), mode="replicate"), sobel_x.transpose(-1, -2))
    edge = ((dx.abs() + dy.abs()) * defect).sum() / defect.sum().clamp_min(1)
    total = local + 0.5 * detection + 0.2 * edge + 0.5 * outside
    return total, dict(local=local.detach(), detection=detection.detach(), edge=edge.detach(), outside=outside.detach())


class MixedRepairData(Dataset):
    def __init__(self, cfg):
        with Path(cfg["data_csv"]).open(encoding="utf-8-sig", newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        self.paths = [resolve_path(row) for row in self.rows]
        pair_dir = Path(cfg["pair_dir"])
        with np.load(pair_dir / "cfg_pairs.npz") as pair:
            self.cfg = {key: pair[key] for key in ("input", "target", "defect")}
        with np.load(pair_dir / "vae_pairs.npz") as pair:
            self.vae = {key: pair[key] for key in ("input", "target", "defect")}
        if not len(self.cfg["input"]) or not len(self.vae["input"]):
            raise ValueError("CFG and VAE local pairs are required")
        self.steps, self.batch, self.seed = cfg["steps"], cfg["batch"], cfg["seed"]

    def __len__(self):
        return self.steps * self.batch

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + index * 7919)
        source_type = int(rng.choice(4, p=(0.4, 0.3, 0.15, 0.15)))
        if source_type in (0, 3):
            row_index = int(rng.integers(len(self.rows)))
            with Image.open(self.paths[row_index]) as image:
                gray = np.asarray(image.convert("L").resize((256, 256), Image.Resampling.BICUBIC), dtype=np.uint8)
            clean = 1 - gray.astype(np.float32) / 255
            if source_type == 0:
                damaged, mask = degrade(clean, rng)
                target = clean
            else:
                damaged, target, mask = clean, clean, np.zeros_like(clean)
        else:
            pair = self.cfg if source_type == 1 else self.vae
            idx = int(rng.integers(len(pair["input"])))
            damaged = 1 - pair["input"][idx].astype(np.float32) / 255
            target = 1 - pair["target"][idx].astype(np.float32) / 255
            mask = pair["defect"][idx].astype(np.float32)
        return (torch.from_numpy(build_features(damaged)), torch.from_numpy(damaged[None]),
                torch.from_numpy(target[None]), torch.from_numpy(np.asarray(mask, dtype=np.float32)[None]),
                source_type)


def train(cfg):
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("RepairNet V2 training requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    dataset = MixedRepairData(cfg)
    loader = DataLoader(dataset, batch_size=cfg["batch"], shuffle=False,
                        num_workers=cfg["workers"], pin_memory=True)
    model = RepairNetV2(tuple(cfg["channels"])).to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)
    out = Path(cfg["output"])
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    started = time.monotonic()
    with (out / "train.jsonl").open("a", buffering=1) as log:
        for step, (features, source, target, defect, source_type) in enumerate(loader, 1):
            features = features.to(device, non_blocking=True).float().to(memory_format=torch.channels_last)
            source = source.to(device, non_blocking=True).float()
            target = target.to(device, non_blocking=True).float()
            defect = defect.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            parts = []
            for begin in range(0, len(features), cfg["microbatch"]):
                sl = slice(begin, begin + cfg["microbatch"])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(features[sl]).float()
                    loss, _ = losses(pred, source[sl], target[sl], defect[sl])
                (loss * len(features[sl]) / len(features)).backward()
                parts.append(loss.detach())
            parameters = [p for p in model.parameters() if p.grad is not None]
            scale = torch.stack(torch._foreach_norm([p.grad for p in parameters])).norm().clamp_min(1e-12).reciprocal().clamp(max=1)
            for parameter in parameters:
                parameter.grad.mul_(scale)
            optimizer.step()
            if step == 1 or step % 10 == 0:
                record = dict(step=step, loss=float(torch.stack(parts).mean()),
                              steps_per_s=step / (time.monotonic() - started),
                              source_counts=torch.bincount(source_type, minlength=4).tolist(),
                              defect_fraction=float(defect.mean()))
                log.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
            if step % cfg["save_every"] == 0 or step == cfg["steps"]:
                path = out / "checkpoints" / f"{step:07d}.pt"
                torch.save(dict(version=2, model=model.state_dict(), config=cfg, step=step), path)
    (out / "completion.json").write_text(json.dumps(dict(step=cfg["steps"], version=2)))


def run_smoke():
    model = RepairNetV2((8, 16, 32, 64))
    x = torch.rand(2, 4, 64, 64)
    source, target, mask = torch.rand(2, 1, 64, 64), torch.rand(2, 1, 64, 64), torch.zeros(2, 1, 64, 64)
    mask[:, :, 28:36, 28:36] = 1
    loss, detail = losses(model(x), source, target, mask)
    loss.backward()
    if not torch.isfinite(loss) or model.out.weight.grad is None:
        raise RuntimeError("RepairNet V2 smoke failed")
    print(json.dumps(dict(status="ok", loss=float(loss.detach()), detail={k: float(v) for k, v in detail.items()})))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        run_smoke()
        return
    if args.config is None:
        parser.error("--config is required unless --smoke is used")
    train(json.loads(args.config.read_text()))


if __name__ == "__main__":
    main()
