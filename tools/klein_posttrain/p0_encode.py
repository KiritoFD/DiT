# -*- coding: utf-8 -*-
"""P0b — 调 tools/encode_aug_latents.py 把 Klein png 重编进训练坐标系（SF=0.18215, SHIFT=0）。"""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def run_encode(plan):
    root = Path(plan['root'])
    cmd = [sys.executable, 'tools/encode_aug_latents.py',
           '--csv', str(root / 'manifest_encode.csv'),
           '--out', str(root / 'latents_klein_v2'),
           '--vae', plan['vae'],
           '--img-root', '.',
           '--batch', '64',
           '--shard-size', str(plan.get('shard_size', 5120)),
           '--workers', '8',
           '--encode-mode', 'mode',
           '--scaling-factor', str(plan['vae_scaling_factor'])]
    print('[encode] ' + ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REPO)
