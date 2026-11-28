# -*- coding: utf-8 -*-
"""Route C (2026-11-16 Klein post-training): residual RGB enhancer, S4/VAE untouched.

x_out = x_in + R_phi(x_in), R ~2M-param UNet-lite. Trained on every (GT -> Klein)
256x256 pair from the P0 manifest with input perturbation (gaussian blur + slight
noise) to bridge the gap between clean GT and real S4 outputs. Loss: L1 + LPIPS(vgg)
+ Sobel edge L1. Inference (apply_enhancer.py): S4 -> SD-VAE decoder -> Enhancer.
"""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .imgops import gauss_blur
from src.train.step import build_cosine_scheduler


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.f = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1),
                               nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return x + self.f(x)


class Enhancer(nn.Module):
    """3->3 residual UNet-lite; final conv zero-init so training starts at identity."""

    def __init__(self, chs=(32, 64, 128)):
        super().__init__()
        self.stem = nn.Conv2d(3, chs[0], 3, padding=1)
        self.down1 = nn.Sequential(ResBlock(chs[0]), nn.Conv2d(chs[0], chs[1], 3, stride=2, padding=1))
        self.down2 = nn.Sequential(ResBlock(chs[1]), nn.Conv2d(chs[1], chs[2], 3, stride=2, padding=1))
        self.mid = nn.Sequential(ResBlock(chs[2]), ResBlock(chs[2]))
        self.up1 = nn.Sequential(ResBlock(chs[2] + chs[1]), nn.Conv2d(chs[2] + chs[1], chs[1], 3, padding=1))
        self.up2 = nn.Sequential(ResBlock(chs[1] + chs[0]), nn.Conv2d(chs[1] + chs[0], chs[0], 3, padding=1))
        self.out = nn.Conv2d(chs[0], 3, 3, padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        s0 = self.stem(x)
        d1 = self.down1(s0)
        d2 = self.down2(d1)
        m = self.mid(d2)
        u1 = self.up1(torch.cat([F.interpolate(m, scale_factor=2, mode='nearest'), d1], dim=1))
        u2 = self.up2(torch.cat([F.interpolate(u1, scale_factor=2, mode='nearest'), s0], dim=1))
        return x + self.out(u2)


class PairData(Dataset):
    def __init__(self, manifest, pairs='all'):
        import csv
        self.rows = []
        for r in csv.DictReader(open(manifest, encoding='utf-8-sig')):
            if pairs == 'qualified' and int(r['qualified']) != 1:
                continue
            self.rows.append((r['gt_path'], r['klein_path']))
        if not self.rows:
            raise ValueError('no pairs selected from ' + manifest)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        from PIL import Image
        gt, kl = self.rows[i]
        a = np.asarray(Image.open(gt).convert('RGB'), copy=True)
        b = np.asarray(Image.open(kl).convert('RGB'), copy=True)
        return (torch.from_numpy(a.transpose(2, 0, 1)).float() / 127.5 - 1,
                torch.from_numpy(b.transpose(2, 0, 1)).float() / 127.5 - 1)


def perturb(x, cfg, gen):
    """Input-side degradation: per-batch gaussian blur sigma + additive noise sigma."""
    sigma = 0.
    if torch.rand((), generator=gen, device='cuda').item() < cfg['blur_prob']:
        sigma = float(torch.rand((), generator=gen, device='cuda').item()) * cfg['blur_max']
    x = gauss_blur(x, sigma)
    if torch.rand((), generator=gen, device='cuda').item() < cfg['noise_prob']:
        ns = float(torch.rand((), generator=gen, device='cuda').item()) * cfg['noise_max']
        x = x + ns * torch.randn_like(x)
    return x


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--stop', type=int, default=0, help='override steps (smoke)')
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    steps = a.stop or int(cfg['steps'])
    out = Path(cfg['out']); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    device = 'cuda'

    model = Enhancer().to(device).to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'[enhancer] params {n_params/1e6:.2f}M', flush=True)
    if n_params > 6e6:
        raise ValueError('enhancer exceeded the 1-5M design budget')
    data = PairData(cfg['manifest'], cfg.get('pairs', 'all'))
    print(f'[enhancer] pairs {len(data)}', flush=True)
    loader = DataLoader(data, batch_size=cfg['batch'], shuffle=True, num_workers=cfg['workers'],
                        pin_memory=True, drop_last=True, persistent_workers=cfg['workers'] > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    sched = build_cosine_scheduler(opt, warmup_steps=cfg['warmup'], total_steps=steps,
                                   min_lr_ratio=cfg['min_lr_ratio'])
    import lpips
    perceptual = lpips.LPIPS(net=cfg['lpips_net'], verbose=False).to(device).eval().requires_grad_(False)
    from src.unet.joint.losses import edge_loss
    gen = torch.Generator(device='cuda').manual_seed(cfg['seed'] + 1)

    metrics = open(out / 'metrics.jsonl', 'a', buffering=1)
    begun = time.monotonic(); step = 0; done_marker = out / 'completion.json'
    if done_marker.exists():
        prev = json.loads(done_marker.read_text())
        if prev.get('step') == steps and sha256(prev['checkpoint']) == prev['checkpoint_sha256']:
            print('[enhancer] already complete, skip', flush=True)
            return
        ck = torch.load(prev['checkpoint'], map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched']); step = ck['step']
        print(f'[enhancer] resume from step {step}', flush=True)
    model.train()
    while step < steps:
        for gt, kl in loader:
            if step >= steps:
                break
            gt = gt.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            kl = kl.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            x = perturb(gt, cfg, gen)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = model(x)
            pred = pred.float()
            l1 = F.l1_loss(pred, kl)
            lp = perceptual(pred, kl).mean()
            ed = edge_loss(pred, kl)
            loss = l1 + cfg['lpips_weight'] * lp + cfg['edge_weight'] * ed
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step(); sched.step(); step += 1
            if step % 50 == 0 or step == 1:
                torch.cuda.synchronize()
                rec = dict(step=step, l1=float(l1), lpips=float(lp), edge=float(ed),
                           lr=sched.get_last_lr()[0],
                           steps_per_s=(step) / max(time.monotonic() - begun, 1e-9),
                           peak_GiB=torch.cuda.max_memory_allocated() / 2**30)
                metrics.write(json.dumps(rec) + '\n'); print(json.dumps(rec), flush=True)
            if step % cfg['ckpt_every'] == 0 or step == steps:
                ck_path = out / f'enh_{step:07d}.pt'
                torch.save(dict(model=copy.deepcopy(model).cpu().state_dict(),
                                opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                                config=cfg), ck_path)
                (out / f'enh_{step:07d}.pt.done').write_text(json.dumps(
                    dict(step=step, sha256=sha256(ck_path), size=ck_path.stat().st_size)))
    metrics.close()
    final = out / f'enh_{steps:07d}.pt'
    done_marker.write_text(json.dumps(dict(step=steps, checkpoint=str(final),
                                           checkpoint_sha256=sha256(final),
                                           seconds=time.monotonic() - begun), indent=2))
    print(f'[enhancer] DONE {final}', flush=True)


if __name__ == '__main__':
    main()
