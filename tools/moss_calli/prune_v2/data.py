"""Top8-only, image-disjoint development splits and fresh FLUX.2 encoding."""
import csv
import hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageFilter
from scipy.ndimage import label, binary_fill_holes, binary_erosion
from .selection import file_sha, save_json


def rows(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def image_digest(row):
    a = np.asarray(Image.open(row['image_path']).convert('L'))
    return hashlib.sha256(a.tobytes()).hexdigest(), a


def prepare(out, csv_path, glyph_dir, model_dir, device, seed):
    from diffusers import AutoencoderKLFlux2
    from src.moss_calli.vae_contract import encode_moss, latent_contract
    out = Path(out)
    inputs = rows(csv_path)
    assert {int(r['calligrapher_id']) for r in inputs} == set(range(8))
    evaluation = sorted(Path(csv_path).parent.glob('eval/*.csv'))
    excluded = set()
    for p in evaluation:
        for row in rows(p):
            excluded.add(image_digest(row)[0])
    groups, seen = defaultdict(list), set()
    for r in inputs:
        digest, a = image_digest(r)
        if digest in excluded or digest in seen:
            continue
        seen.add(digest)
        ink = a < 180
        holes = label(binary_fill_holes(ink) & ~ink)[1]
        edge = (ink & ~binary_erosion(ink)).sum() / max(1, ink.sum())
        complexity = min(3, int(edge * 12))
        ink_bin = min(3, int(ink.mean() * 12))
        group = (r['calligrapher_id'], r['script_id'], complexity, ink_bin, min(2, holes))
        r = dict(r, image_sha256=digest, stratum=list(group))
        groups[group].append(r)
    rng = np.random.default_rng(seed)
    for group in groups.values():
        rng.shuffle(group)
    ordered = []
    while groups:
        keys = list(groups)
        rng.shuffle(keys)
        for k in keys:
            ordered.append(groups[k].pop())
            if not groups[k]:
                del groups[k]
    assert len(ordered) >= 5120
    # Interleave valid throughout the stratified round-robin window.
    selected = ordered[:5120]
    valid = np.arange(0, 5120, 5)
    train = np.setdiff1d(np.arange(5120), valid)
    np.savez(out / 'split.npz', train=train, valid=valid)
    save_json(out / 'samples.json', selected)
    manifest = dict(csv=str(csv_path), csv_sha256=file_sha(csv_path), seed=seed,
                    train=4096, valid=1024, unique_eligible=len(ordered),
                    excluded_eval_hashes=len(excluded),
                    evaluation_csvs={str(p): file_sha(p) for p in evaluation},
                    stratification=['writer', 'script', 'edge_ink_complexity', 'ink_ratio', 'holes'],
                    note='prune_valid is excluded from all mask calibration/optimization')
    save_json(out / 'data_manifest.json', manifest)
    vae = AutoencoderKLFlux2.from_pretrained(str(model_dir), subfolder='vae',
                                             torch_dtype=torch.float32).eval().to(device)
    vae.requires_grad_(False)
    array = np.lib.format.open_memmap(out / 'latents.npy', mode='w+', dtype=np.float16,
                                       shape=(5120, 128, 16, 16))
    for start in range(0, 5120, 8):
        images = [np.asarray(Image.open(r['image_path']).convert('RGB'), dtype=np.float32)
                  for r in selected[start:start + 8]]
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device) / 127.5 - 1
        with torch.no_grad():
            array[start:start + len(images)] = encode_moss(vae, x).half().cpu().numpy()
        if start % 256 == 0:
            print(f'[encode] {start}/5120', flush=True)
    array.flush()
    contract = latent_contract(vae, model_dir)
    contract.update(sha256=file_sha(out / 'latents.npy'),
                    bn_running_mean=vae.bn.running_mean.cpu().tolist(),
                    bn_running_var=vae.bn.running_var.cpu().tolist())
    save_json(out / 'latent_contract.json', contract)
    glyphs = {(r['script_id'], r['character']): r for r in rows(Path(glyph_dir) / 'index.csv')}
    g = []
    for row in selected:
        entry = glyphs[(row['script_id'], row['character'])]
        im = Image.open(Path(glyph_dir) / entry['path']).convert('L')
        g.append(np.asarray(im.filter(ImageFilter.GaussianBlur(.65)), dtype=np.uint8))
    np.save(out / 'glyphs.npy', np.stack(g)[:, None])
    manifest['glyphs_sha256'] = file_sha(out / 'glyphs.npy')
    manifest['glyph_source_index_sha256'] = file_sha(Path(glyph_dir) / 'index.csv')
    save_json(out / 'data_manifest.json', manifest)
    del vae
    torch.cuda.empty_cache()


class Data:
    def __init__(self, out, device, seed):
        self.z = np.load(Path(out) / 'latents.npy', mmap_mode='r')
        self.g = np.load(Path(out) / 'glyphs.npy', mmap_mode='r')
        split = np.load(Path(out) / 'split.npz')
        self.train, self.valid = split['train'], split['valid']
        self.rng = np.random.default_rng(seed)
        self.device = device

    def batch(self, count=8, ids=None):
        if ids is None:
            ids = self.rng.choice(self.train, count, replace=False)
        z = torch.from_numpy(np.array(self.z[ids])).float().to(self.device)
        g = torch.from_numpy(np.array(self.g[ids])).float().to(self.device) / 255
        return z, g
