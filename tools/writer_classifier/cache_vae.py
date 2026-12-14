"""Cache stock-VAE reconstruction views without changing source split membership."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--vae', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    rows = list(csv.DictReader(args.manifest.open(encoding='utf-8-sig')))
    if args.limit:
        rows = rows[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    vae = AutoencoderKL.from_pretrained(args.vae, local_files_only=True)
    vae.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
    weights = torch.tensor([.299, .587, .114], device='cuda')[None, :, None, None]
    started = time.monotonic()
    for begin in range(0, len(rows), args.batch):
        batch = rows[begin:begin + args.batch]
        pending = []
        for row in batch:
            # Hash the short path string, never the image or latent bytes.
            name = hashlib.sha256(row['image_path'].encode()).hexdigest()[:24] + '.png'
            row['vae_image_path'] = str(args.output / name)
            if not Path(row['vae_image_path']).exists():
                pending.append(row)
        if pending:
            images = []
            for row in pending:
                with Image.open(row['image_path']) as im:
                    gray = np.asarray(im.convert('L').resize((256, 256), Image.Resampling.LANCZOS)).copy()
                if row['invert_polarity'] == '1':
                    gray = 255 - gray
                images.append(torch.from_numpy(gray))
            x = torch.stack(images)[:, None].cuda().float().div_(127.5).sub_(1).repeat(1, 3, 1, 1)
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                latent = vae.encode(x).latent_dist.mode()
                reconstructed = vae.decode(latent).sample.float()
                gray = ((reconstructed * weights).sum(1).clamp(-1, 1) + 1).mul(127.5).round().byte().cpu().numpy()
            for row, pixels in zip(pending, gray):
                dest = Path(row['vae_image_path'])
                temporary = dest.with_suffix('.tmp')
                Image.fromarray(pixels).save(temporary, format='PNG')
                os.replace(temporary, dest)
        if begin % (args.batch * 20) == 0:
            count = min(begin + args.batch, len(rows))
            seconds = time.monotonic() - started
            print(json.dumps(dict(stage='vae_cache', rows=count, total=len(rows), seconds=seconds,
                                  rows_per_s=count / seconds, eta_s=(len(rows) - count) * seconds / count)), flush=True)
    destination = args.output / 'manifest.csv'
    temporary = destination.with_suffix('.tmp')
    fields = list(rows[0])
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, destination)
    provenance = dict(source_manifest=str(args.manifest), source_csv_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                      manifest=str(destination), manifest_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                      rows=len(rows), vae=args.vae, encode='posterior_mode', gray='0.299R+0.587G+0.114B',
                      scope='single-character source views; source splits unchanged; no generated S4 labels',
                      seconds=time.monotonic() - started, limited_smoke=bool(args.limit))
    (args.output / 'complete.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(json.dumps(provenance), flush=True)


if __name__ == '__main__':
    main()
