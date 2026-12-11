"""Positive sharpness/completeness and aesthetic losses for the 4-arm queue."""
import math
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from tools.posttrain_1203.supervision.losses import decoded_to_ink
from tools.posttrain_1205_special.losses import radon_cdf_swd_loss


def gradient(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gx = 0.5 * (x[:, :, :, 2:] - x[:, :, :, :-2])
    gy = 0.5 * (x[:, :, 2:, :] - x[:, :, :-2, :])
    return F.pad(gx, (1, 1, 0, 0), mode="replicate"), F.pad(gy, (0, 0, 1, 1), mode="replicate")


def laplacian(x: torch.Tensor) -> torch.Tensor:
    kernel = x.new_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kernel)


def fft_highfreq_loss(v_pred: torch.Tensor, v_target: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    """Parseval-normalized high-frequency weighted velocity MSE, per sample."""
    error = v_pred.float() - v_target.float()
    height, width = error.shape[-2:]
    fy = torch.fft.fftfreq(height, device=error.device, dtype=error.dtype)
    fx = torch.fft.rfftfreq(width, device=error.device, dtype=error.dtype)
    radius = torch.sqrt(fy[:, None].square() + fx[None, :].square())
    weight = 1.0 + float(gamma) * radius / radius.max().clamp_min(1e-6)
    spectrum = torch.fft.rfft2(error, norm="ortho")
    power = spectrum.real.square() + spectrum.imag.square()
    return (power * weight[None, None]).sum(dim=(1, 2, 3)) / float(error[0].numel())


def sharp_complete_loss(ink_pred: torch.Tensor, ink_ref: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    gx, gy = gradient(ink_pred)
    rgx, rgy = gradient(ink_ref)
    lap = laplacian(ink_pred)
    rlap = laplacian(ink_ref)
    sharp = (torch.abs(gx - rgx) + torch.abs(gy - rgy)).mean() + 0.5 * torch.abs(lap - rlap).mean()
    core = (ink_ref > 0.5).float()
    complete = (core * F.relu(0.82 - ink_pred).square()).sum() / (core.sum() + 1e-6)
    crisp = (16.0 * ink_pred.square() * (1.0 - ink_pred).square()).mean()
    overink = F.relu(ink_pred.mean(dim=(1, 2, 3)) - 1.05 * ink_ref.mean(dim=(1, 2, 3))).square().mean()
    loss = sharp + 0.5 * complete + 0.1 * crisp + 0.25 * overink
    return loss, {"sharp": sharp.detach(), "complete": complete.detach(),
                  "crisp": crisp.detach(), "overink": overink.detach()}


def edge_gram_loss(ink_pred: torch.Tensor, ink_ref: torch.Tensor) -> torch.Tensor:
    def features(x):
        gx, gy = gradient(x)
        lap = laplacian(x)
        return torch.cat((gx, gy, lap), dim=1).flatten(2)

    pred = features(ink_pred)
    ref = features(ink_ref)
    pred_gram = torch.bmm(pred, pred.transpose(1, 2)) / pred.shape[-1]
    ref_gram = torch.bmm(ref, ref.transpose(1, 2)) / ref.shape[-1]
    return F.mse_loss(pred_gram, ref_gram)


def lpips_aesthetic_loss(rgb_pred: torch.Tensor, rgb_ref: torch.Tensor,
                         ink_pred: torch.Tensor, ink_ref: torch.Tensor,
                         perceptual_fn) -> tuple[torch.Tensor, dict[str, float]]:
    perceptual = perceptual_fn(rgb_pred, rgb_ref).mean()
    texture = edge_gram_loss(ink_pred, ink_ref)
    rhythm = radon_cdf_swd_loss(ink_pred, ink_ref)
    overink = F.relu(ink_pred.mean(dim=(1, 2, 3)) - 1.05 * ink_ref.mean(dim=(1, 2, 3))).square().mean()
    loss = perceptual + 1.0 * texture + 10.0 * rhythm + 0.25 * overink
    return loss, {"lpips": perceptual.detach(), "edge_gram": texture.detach(),
                  "radon": rhythm.detach(), "overink": overink.detach()}


class ReferenceBank:
    """Bounded CPU cache of training RGB references and ink maps."""
    def __init__(self, rows_by_id: dict[int, dict], max_items: int = 4096, workers: int = 8):
        self.rows_by_id = rows_by_id
        self.max_items = int(max_items)
        self.cache: OrderedDict[int, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def _load(self, iid: int):
        path = Path(self.rows_by_id[iid]["image_path"])
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC), dtype=np.float32)
        ink = 1.0 - rgb.astype(np.float32).mean(axis=2) / 255.0
        rgb_t = torch.from_numpy(rgb.transpose(2, 0, 1).copy()) / 127.5 - 1.0
        ink_t = torch.from_numpy(ink.copy()).unsqueeze(0)
        return rgb_t, ink_t

    def get_many(self, ids: list[int]):
        for iid in ids:
            if iid in self.cache:
                self.cache.move_to_end(iid)
        missing = [iid for iid in ids if iid not in self.cache]
        if missing:
            for iid, value in zip(missing, self.pool.map(self._load, missing)):
                self.cache[iid] = value
                if len(self.cache) > self.max_items:
                    self.cache.popitem(last=False)
        values = [self.cache[iid] for iid in ids]
        return (torch.stack([v[0] for v in values]), torch.stack([v[1] for v in values]))

    def close(self):
        self.pool.shutdown(wait=True)
