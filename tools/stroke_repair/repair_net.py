"""Train a 1-3M pixel residual U-Net on synthetic clean7 stroke defects."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.geometry_memmap.fields import build_fields


class DoubleConv(torch.nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            torch.nn.GroupNorm(8, outputs), torch.nn.SiLU(),
            torch.nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            torch.nn.GroupNorm(8, outputs), torch.nn.SiLU())

    def forward(self, x):
        return self.net(x)


class RepairNet(torch.nn.Module):
    def __init__(self, channels=(16, 32, 64, 128)):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.down1 = DoubleConv(5, c1)
        self.down2 = DoubleConv(c1, c2)
        self.down3 = DoubleConv(c2, c3)
        self.down4 = DoubleConv(c3, c4)
        self.up3 = DoubleConv(c3 + c4, c3)
        self.up2 = DoubleConv(c2 + c3, c2)
        self.up1 = DoubleConv(c1 + c2, c1)
        self.out = torch.nn.Conv2d(c1, 1, 1)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)

    def forward(self, x):
        a = self.down1(x)
        b = self.down2(F.max_pool2d(a, 2))
        c = self.down3(F.max_pool2d(b, 2))
        d = self.down4(F.max_pool2d(c, 2))
        u = F.interpolate(d, size=c.shape[-2:], mode="bilinear", align_corners=False)
        u = self.up3(torch.cat((u, c), 1))
        u = F.interpolate(u, size=b.shape[-2:], mode="bilinear", align_corners=False)
        u = self.up2(torch.cat((u, b), 1))
        u = F.interpolate(u, size=a.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(self.up1(torch.cat((u, a), 1)))


def repair_image(model, ink, defect, device="cpu"):
    model.eval()
    features = torch.from_numpy(build_features(ink, defect))[None].to(device)
    with torch.inference_mode(), torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        residual = model(features).float()[0, 0] * torch.from_numpy(defect).to(device)
        repaired = (torch.from_numpy(ink).to(device) + residual).clamp(0, 1)
    return repaired.cpu().numpy()


def build_features(ink, defect):
    ink = np.asarray(ink, dtype=np.float32)
    defect = np.asarray(defect, dtype=np.float32)
    fields, reason, _ = build_fields(np.clip(1.0 - ink, 0, 1))
    if reason:
        fields = np.stack((ink, np.zeros_like(ink), np.zeros_like(ink), np.zeros_like(ink),
                           np.zeros_like(ink)))
    return np.stack((ink, fields[1], fields[2], fields[3], defect)).astype(np.float32)


def _unit(vector):
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-6 else np.array([1.0, 0.0], np.float32)


def _paint_line(image, start, vector, length, width, value):
    end = np.rint(start + vector * length).astype(int)
    cv2.line(image, tuple(np.rint(start).astype(int)), tuple(end), float(value), width, cv2.LINE_8)


def _local_tangent(points, index, radius=6):
    center_yx = points[index].astype(np.float32)
    offsets_yx = points.astype(np.float32) - center_yx
    local_yx = offsets_yx[(offsets_yx ** 2).sum(1) <= radius ** 2]
    if len(local_yx) < 2:
        raise ValueError("Need at least two nearby skeleton points to estimate tangent")
    centered_xy = local_yx[:, ::-1] - local_yx[:, ::-1].mean(0)
    eigenvalues, eigenvectors = np.linalg.eigh(centered_xy.T @ centered_xy)
    tangent = eigenvectors[:, np.argmax(eigenvalues)].astype(np.float32)
    return _unit(tangent)


def degrade(clean, rng):
    """Apply one primary defect plus occasional secondary defects on CPU."""
    clean = np.asarray(clean, dtype=np.float32)
    fields, reason, _ = build_fields(1.0 - clean)
    skeleton = fields[1] > 0.5
    if reason or not skeleton.any():
        raise ValueError("Cannot degrade an empty or ambiguous clean glyph")
    points = np.argwhere(skeleton)
    damaged = clean.copy()
    synthetic = np.zeros_like(clean, dtype=np.uint8)
    operation = int(rng.integers(4))
    index = int(rng.integers(len(points)))
    center = points[index][::-1].astype(np.float32)
    tangent = _local_tangent(points, index)
    tangent_angle = math.atan2(tangent[1], tangent[0])
    angle = tangent_angle + float(rng.uniform(-0.7, 0.7))
    vector = np.array([math.cos(angle), math.sin(angle)], np.float32)
    if operation == 0:
        length = int(rng.integers(1, 7))
        width = int(rng.integers(1, 4))
        _paint_line(synthetic, center, vector, length, width, 1)
        damaged[synthetic > 0] *= float(rng.uniform(0.0, 0.22))
    elif operation == 1:
        radius = int(rng.integers(5, 13))
        local = np.zeros_like(synthetic)
        cv2.circle(local, tuple(center.astype(int)), radius, 1, -1)
        synthetic |= local
        damaged *= np.where(local > 0, float(rng.uniform(0.15, 0.7)), 1.0)
    elif operation == 2:
        radius = int(rng.integers(6, 12))
        x, y = center.astype(int)
        x0, x1 = max(0, x - radius), min(clean.shape[1], x + radius + 1)
        y0, y1 = max(0, y - radius), min(clean.shape[0], y + radius + 1)
        patch = damaged[y0:y1, x0:x1]
        shift = int(rng.choice((-2, -1, 1, 2)))
        matrix = np.float32([[1, 0, shift], [0, 1, shift]])
        moved = cv2.warpAffine(patch, matrix, (patch.shape[1], patch.shape[0]),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        damaged[y0:y1, x0:x1] = moved
        synthetic[y0:y1, x0:x1] = 1
    else:
        length = int(rng.integers(8, 17))
        width = int(rng.integers(1, 3))
        side = -1 if rng.random() < 0.5 else 1
        spur_angle = tangent_angle + side * float(rng.uniform(1.3, 2.5))
        _paint_line(synthetic, center, np.array([math.cos(spur_angle), math.sin(spur_angle)]), length, width, 1)
        damaged[synthetic > 0] = np.maximum(damaged[synthetic > 0], float(rng.uniform(0.65, 1.0)))
    if rng.random() < 0.3:
        local = np.zeros_like(synthetic)
        cv2.circle(local, tuple(center.astype(int)), int(rng.integers(3, 8)), 1, -1)
        synthetic |= local
        damaged *= np.where(local > 0, float(rng.uniform(0.4, 0.85)), 1.0)
    changed = (np.abs(damaged - clean) > 0.02) | (synthetic > 0)
    defect = cv2.dilate(changed.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if not defect.any():
        raise RuntimeError("Synthetic degradation produced an empty defect")
    return np.clip(damaged, 0, 1).astype(np.float32), defect.astype(np.float32)


def resolve_path(row):
    path = Path(row["image_path"])
    if path.is_absolute():
        return path
    path = ROOT / path
    if path.exists():
        return path
    return ROOT / "assets/clean7/images" / f"{int(row['img_id']) // 1000:03d}" / f"{int(row['img_id'])}.png"


class CleanDefects(Dataset):
    def __init__(self, csv_path, size, seed, steps, batch):
        with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        if not self.rows:
            raise ValueError("Empty clean7 CSV")
        self.paths = [resolve_path(row) for row in self.rows]
        self.size, self.seed = size, seed
        self.steps, self.batch = steps, batch

    def __len__(self):
        return self.steps * self.batch

    def __getitem__(self, index):
        step, offset = divmod(index, self.batch)
        row_index = int(np.random.default_rng(self.seed + step * 1000003 + offset).integers(len(self.rows)))
        with Image.open(self.paths[row_index]) as image:
            gray = np.asarray(image.convert("L").resize((self.size, self.size), Image.Resampling.BICUBIC),
                              dtype=np.float32) / 255.0
        clean = 1.0 - gray
        rng = np.random.default_rng(self.seed + index * 7919)
        damaged, defect = degrade(clean, rng)
        return (torch.from_numpy(build_features(damaged, defect)),
                torch.from_numpy((clean - damaged)[None]), torch.from_numpy(defect[None]))


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    required = ("output", "data_csv", "steps", "batch", "microbatch", "lr", "save_every", "seed")
    for key in required:
        if key not in cfg:
            raise KeyError(f"Missing repair config field: {key}")
    cfg.setdefault("image_size", 256)
    cfg.setdefault("channels", [24, 48, 96, 192])
    cfg.setdefault("weight_decay", 0.01)
    if cfg["microbatch"] < 1 or cfg["microbatch"] > cfg["batch"]:
        raise ValueError("microbatch must be in [1, batch]")
    if cfg["image_size"] % 8:
        raise ValueError("image_size must be divisible by 8")
    return cfg


def run_smoke():
    torch.manual_seed(7)
    probe = np.zeros((32, 48), dtype=np.uint8)
    _paint_line(probe, np.array((8, 19), np.float32), np.array((1, 0), np.float32), 10, 1, 1)
    if not probe[19, 8:19].all() or probe[8:19, 19].any():
        raise RuntimeError("Synthetic x/y line coordinates are transposed")
    points = np.array([(24, x) for x in range(16, 33)], dtype=np.int32)
    tangent = _local_tangent(points, 8)
    if abs(float(tangent[0])) < 0.99:
        raise RuntimeError("Local skeleton tangent is not aligned with the horizontal stroke")
    model = RepairNet((24, 48, 96, 192))
    parameters = sum(p.numel() for p in model.parameters())
    if not 1_000_000 <= parameters <= 3_000_000:
        raise RuntimeError(f"RepairNet has {parameters} parameters, expected 1-3M")
    torch.nn.init.normal_(model.out.weight, std=0.01)
    clean = np.zeros((64, 64), np.float32)
    cv2.line(clean, (12, 32), (50, 32), 1.0, 5, cv2.LINE_AA)
    damaged, defect = degrade(clean, np.random.default_rng(3))
    if not defect.any() or not np.isfinite(damaged).all():
        raise RuntimeError("Synthetic degradation produced invalid data")
    features = torch.from_numpy(build_features(damaged, defect))[None]
    residual = model(features)
    defect_tensor = torch.from_numpy(defect)[None, None]
    changed_outside = float((residual * defect_tensor * (1 - defect_tensor)).abs().sum().detach())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    target = torch.from_numpy((clean - damaged)[None, None])
    (residual * defect_tensor - target).square().mean().backward()
    optimizer.step()
    if changed_outside != 0:
        raise RuntimeError("Masked residual changed pixels outside the defect")
    repaired = repair_image(model, damaged, defect)
    outside = defect == 0
    if not np.array_equal(repaired[outside], damaged[outside]):
        raise RuntimeError("repair_image changed pixels outside the defect")
    print(json.dumps(dict(status="ok", parameters=parameters, shape=list(residual.shape),
                          defect_pixels=int(defect.sum()),
                          max_abs_residual=float(residual.detach().abs().max()))))


def train(cfg):
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("Full repair training requires CUDA; use --smoke for CPU verification")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    dataset = CleanDefects(cfg["data_csv"], cfg["image_size"], cfg["seed"], cfg["steps"], cfg["batch"])
    loader = DataLoader(dataset, batch_size=cfg["batch"], shuffle=False, num_workers=cfg.get("workers", 4), pin_memory=True)
    model = RepairNet(tuple(cfg["channels"])).to(device).to(memory_format=torch.channels_last)
    parameters = sum(p.numel() for p in model.parameters())
    if not 1_000_000 <= parameters <= 3_000_000:
        raise RuntimeError(f"RepairNet has {parameters} parameters, expected 1-3M")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)
    output = Path(cfg["output"])
    (output / "checkpoints").mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(cfg, indent=2))
    started = time.monotonic()
    with (output / "train.jsonl").open("a", buffering=1) as log:
        for step, (features, target, defect) in enumerate(loader, 1):
            features = features.to(device, non_blocking=True).float().to(memory_format=torch.channels_last)
            target = target.to(device, non_blocking=True).float()
            defect = defect.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            loss_parts = []
            for begin in range(0, len(features), cfg["microbatch"]):
                part = slice(begin, begin + cfg["microbatch"])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    residual = model(features[part]).float() * defect[part]
                    difference = residual - target[part]
                    loss = difference.square().mean() + 0.5 * difference.abs().mean()
                (loss * len(features[part]) / len(features)).backward()
                loss_parts.append(loss.detach())
            parameters_with_grad = [p for p in model.parameters() if p.grad is not None]
            norms = torch._foreach_norm([p.grad for p in parameters_with_grad])
            scale = torch.stack(norms).norm().clamp_min(1e-12).reciprocal().clamp(max=1.0)
            for parameter in parameters_with_grad:
                parameter.grad.mul_(scale)
            optimizer.step()
            if step == 1 or step % 10 == 0:
                record = dict(step=step, loss=float(torch.stack(loss_parts).mean()),
                              steps_per_s=step / (time.monotonic() - started))
                log.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
            if step % cfg["save_every"] == 0 or step == cfg["steps"]:
                path = output / "checkpoints" / f"{step:07d}.pt"
                torch.save(dict(model=model.state_dict(), config=cfg, step=step), path)
    (output / "completion.json").write_text(json.dumps(dict(step=cfg["steps"], parameters=parameters)))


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
    train(load_config(args.config))


if __name__ == "__main__":
    main()
