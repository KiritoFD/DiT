"""Top8-only latent preparation and the repository's bound strong STD bank."""
import argparse
import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image, ImageFilter
from tools.moss_calli.prune_v2.data import image_digest, rows
from tools.moss_calli.prune_v2.selection import file_sha, save_json

PRUNE = Path('assets/moss_prune_v2_20261116')
TOP8 = Path('assets/new8_20261115')


def prepare(out):
    from diffusers import AutoencoderKLFlux2
    from src.moss_calli.vae_contract import encode_moss
    from src.utils.std_soft_glyph import FontFace, render_base_mask
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'READY.json').exists():
        return
    prune_rows = json.loads((PRUNE / 'data/samples.json').read_text())
    split = np.load(PRUNE / 'data/split.npz')
    valid_hashes = {prune_rows[i]['image_sha256'] for i in split['valid']}
    excluded = set()
    for p in sorted((TOP8 / 'eval').glob('*.csv')):
        excluded.update(image_digest(r)[0] for r in rows(p))
    selected, seen = [], set()
    for r in rows(TOP8 / 'train.csv'):
        digest, _ = image_digest(r)
        if digest in excluded or digest in seen:
            continue
        seen.add(digest)
        selected.append(dict(r, image_sha256=digest))
    train = np.array([i for i, r in enumerate(selected) if r['image_sha256'] not in valid_hashes])
    valid = np.array([i for i, r in enumerate(selected) if r['image_sha256'] in valid_hashes])
    assert len(valid) == 1024 and len(train) == 14383
    save_json(out / 'rows.json', selected)
    np.savez(out / 'split.npz', train=train, valid=valid)
    n = len(selected)
    path = out / 'latents.npy'
    latents = np.lib.format.open_memmap(path, mode='r+' if path.exists() else 'w+',
                                      dtype=np.float16, shape=(n, 128, 16, 16))
    done_path = out / 'encoded.npy'
    done = np.load(done_path) if done_path.exists() else np.zeros(n, dtype=bool)
    prior = np.load(PRUNE / 'data/latents.npy', mmap_mode='r')
    prior_lookup = {r['image_sha256']: i for i, r in enumerate(prune_rows)}
    for i, r in enumerate(selected):
        if r['image_sha256'] in prior_lookup:
            latents[i] = prior[prior_lookup[r['image_sha256']]]
            done[i] = True
    remaining = np.flatnonzero(~done)
    print(f'[prepare] train={len(train)} valid={len(valid)} reuse={done.sum()} encode={len(remaining)}', flush=True)
    vae_dir = Path('pretrained_models/moss_image_base_minimal')
    vae = AutoencoderKLFlux2.from_pretrained(str(vae_dir), subfolder='vae', torch_dtype=torch.float32).cuda().eval()
    vae.requires_grad_(False)
    with torch.no_grad():
        for start in range(0, len(remaining), 16):
            ids = remaining[start:start + 16]
            images = [np.asarray(Image.open(selected[i]['image_path']).convert('RGB'), dtype=np.float32) for i in ids]
            x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).cuda() / 127.5 - 1
            latents[ids] = encode_moss(vae, x).half().cpu().numpy()
            done[ids] = True
            if start % 256 == 0:
                latents.flush(); np.save(done_path, done)
                print(f'[encode] {start}/{len(remaining)}', flush=True)
    latents.flush(); np.save(done_path, done)
    assert done.all()
    del vae
    torch.cuda.empty_cache()
    if not (out / 'std_hr.pt').exists():
        subprocess.run(['/usr/local/miniconda3/envs/py312/bin/python', '-m',
                        'tools.moss_calli.recovery.data', '--out', str(out), '--render-only'], check=True)
    if not (out / 'std_bank.pt').exists():
        subprocess.run([sys.executable, '-m', 'tools.u100_pretrain.precompute_bank',
                        '--raw', str(out / 'std_hr.pt'), '--store', str(TOP8 / 'std_bbox64'),
                        '--out', str(out / 'std_bank.pt'), '--variants', '8', '--batch', '64'], check=True)
    source = torch.load(out / 'std_hr.pt', map_location='cpu', weights_only=True, mmap=True)
    artifacts = ['rows.json', 'split.npz', 'latents.npy', 'clean.npy', 'eval_glyph.npy', 'glyph_keys.json', 'std_bank.pt']
    save_json(out / 'READY.json', dict(train=len(train), valid=len(valid), csv=str(TOP8 / 'train.csv'),
        csv_sha256=file_sha(TOP8 / 'train.csv'), source_index_sha256=source['source_index_sha256'],
        font_sha256=source['font_sha256'], renderer='py312 Pillow12 original Top8 environment',
        reused_prune_latents=5120, clean_sigma=0., eval_sigma=.65, strong_variants_per_tier=8,
        artifact_sha256={name: file_sha(out / name) for name in artifacts}))


def render_glyphs(out):
    from src.utils.std_soft_glyph import FontFace, render_base_mask
    # Re-render exactly the font face recorded by the current Top8 glyph index.
    # The old Top10 high-res cache cannot be substituted after the Top8 font change.
    index = rows(TOP8 / 'std_bbox64/index.csv')
    keys, high, clean, evaluation = [], [], [], []
    fonts = {}
    for r in index:
        face = FontFace(r['font_path'], int(r['font_face']))
        if face.path not in fonts:
            fonts[face.path] = file_sha(face.path)
        raw = render_base_mask(r['character'], face, output_size=256)
        base = Image.open(TOP8 / 'std_bbox64' / r['path']).convert('L')
        assert np.array_equal(np.asarray(raw.resize((64, 64), Image.Resampling.BOX)), np.asarray(base)), (r['script_id'], r['character'])
        keys.append((int(r['script_id']), r['character']))
        high.append(torch.from_numpy(np.array(raw, copy=True))[None])
        clean.append(np.array(base, copy=True))
        evaluation.append(np.array(base.filter(ImageFilter.GaussianBlur(.65)), copy=True))
    np.save(out / 'clean.npy', np.stack(clean)[:, None])
    np.save(out / 'eval_glyph.npy', np.stack(evaluation)[:, None])
    save_json(out / 'glyph_keys.json', keys)
    source_hash = file_sha(TOP8 / 'std_bbox64/index.csv')
    torch.save(dict(version=1, source_kind='font_rerender', masks=torch.stack(high), keys=keys,
                    source_index_sha256=source_hash, font_sha256=fonts), out / 'std_hr.pt')
    del high


class Data:
    def __init__(self, out, seed=90):
        from src.train.pair_rank import PairMixtureSampler
        self.out = Path(out)
        self.rows = json.loads((self.out / 'rows.json').read_text())
        splits = np.load(self.out / 'split.npz')
        self.train, self.valid = splits['train'], splits['valid']
        self.latents = np.load(self.out / 'latents.npy', mmap_mode='r')
        self.clean = torch.from_numpy(np.load(self.out / 'clean.npy'))
        self.eval_glyph = torch.from_numpy(np.load(self.out / 'eval_glyph.npy'))
        keys = json.loads((self.out / 'glyph_keys.json').read_text())
        lookup = {tuple(k): i for i, k in enumerate(keys)}
        self.glyph_ids = np.array([lookup[(int(r['script_id']), r['character'])] for r in self.rows])
        self.writers = np.array([int(r['calligrapher_id']) for r in self.rows])
        script_map = {0: 0, 3: 1, 8: 2}
        self.scripts = np.array([script_map[int(r['script_id'])] for r in self.rows])
        bank = torch.load(self.out / 'std_bank.pt', weights_only=True, mmap=True, map_location='cpu')
        assert bank['version'] == 2 and bank['source_index_sha256'] == file_sha(TOP8 / 'std_bbox64/index.csv')
        assert [tuple(k) for k in keys] == bank['keys']
        self.bank = bank['variants'].pin_memory()
        self.sampler = PairMixtureSampler(SimpleNamespace(samples=[self.rows[i] for i in self.train]),
                                           batch_size=512, steps=1000, seed=seed, fraction=.30)

    def batches(self, step):
        epoch, skip = divmod(step, 1000)
        while True:
            self.sampler.set_epoch(epoch)
            source = itertools.islice(iter(self.sampler), skip * 512, None)
            for _ in range(skip, 1000):
                local = np.fromiter(itertools.islice(source, 512), dtype=np.int64, count=512)
                yield self.train[local]
            epoch += 1; skip = 0

    def fetch(self, ids, step, augment=True):
        from src.utils.std_shape_aug import mixture
        ids = np.asarray(ids)
        z = torch.from_numpy(np.array(self.latents[ids])).pin_memory().cuda(non_blocking=True).float()
        glyph_ids = torch.from_numpy(self.glyph_ids[ids])
        clean = self.clean[glyph_ids].pin_memory().cuda(non_blocking=True).float() / 255
        if augment:
            tiers = torch.multinomial(torch.tensor(mixture(step)), len(ids), replacement=True)
            variants = torch.randint(8, (len(ids),))
            sampled = self.bank[glyph_ids, (tiers - 1).clamp_min(0), variants].pin_memory().cuda(non_blocking=True).float()
            g = torch.where((tiers == 0).cuda()[:, None, None, None], clean, sampled)
        else:
            g = self.eval_glyph[glyph_ids].pin_memory().cuda(non_blocking=True).float() / 255
        w = torch.from_numpy(self.writers[ids]).cuda()
        s = torch.from_numpy(self.scripts[ids]).cuda()
        return z, g, w, s


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--render-only', action='store_true')
    args = parser.parse_args()
    render_glyphs(args.out) if args.render_only else prepare(args.out)
