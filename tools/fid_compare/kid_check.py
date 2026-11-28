"""Recompute KID from cached CleanFID features; extract references only if absent."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from cleanfid import fid

from run import RUNS as FID_RUNS, frechet

ROOT = Path('/root/Workspace/DiT')
OUT = ROOT / 'assets/fid_compare_v4_v5_20261128'
RUNS = [(phase, step) for phase, step, _ in FID_RUNS]


def kid_unbiased(x, y, degree=3, gamma=1.0, coef0=1.0):
    d = x.shape[1]
    def kernel(a, b):
        return (gamma * (a @ b.T) / d + coef0) ** degree
    n, m = len(x), len(y)
    assert n > 1 and m > 1
    kxx = kernel(x, x)
    kyy = kernel(y, y)
    kxy = kernel(x, y)
    sum_xx = (kxx.sum() - np.trace(kxx)) / (n * (n - 1))
    sum_yy = (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
    sum_xy = kxy.mean()
    return sum_xx + sum_yy - 2 * sum_xy


def kid_bootstrap_ci(x, y, n_boot=500, seed=0, paired=False):
    """Bootstrap MMD^2; paired resampling preserves matched evaluation IDs."""
    d = x.shape[1]
    kernel = lambda a, b: (a @ b.T / d + 1.0) ** 3
    kxx, kyy, kxy = kernel(x, x), kernel(y, y), kernel(x, y)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        ix = rng.integers(0, len(x), len(x))
        iy = ix if paired else rng.integers(0, len(y), len(y))
        xx = kxx[np.ix_(ix, ix)]
        yy = kyy[np.ix_(iy, iy)]
        xy = kxy[np.ix_(ix, iy)]
        values.append((xx.sum() - np.trace(xx)) / (len(ix) * (len(ix) - 1))
            + (yy.sum() - np.trace(yy)) / (len(iy) * (len(iy) - 1))
            - 2 * xy.mean())
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def main():
    reference = np.load(OUT / 'features/GT200.npz')['features']
    real = build_real_reference(n=4096)
    results = []
    for phase, step in RUNS:
        gen = np.load(OUT / 'features' / f'{phase}_{step}_individual_cpu.npz')['features']
        value = float(kid_unbiased(gen, reference))
        lo, hi = kid_bootstrap_ci(gen, reference, paired=True)
        kid_real = float(kid_unbiased(gen, real))
        results.append(dict(phase=phase, step=step,
            kid_gt200=value, kid_gt200_ci95=[lo, hi],
            kid_real4096_train_diagnostic=kid_real,
            fid_train4096_diagnostic=frechet(gen, real)))
        print(json.dumps(results[-1]), flush=True)
    # Row permutation leaves the empirical cross-kernel sum unchanged.
    self_kid = float(kid_unbiased(reference, reference))
    rng = np.random.default_rng(1)
    perm = rng.permutation(reference)
    control = float(kid_unbiased(perm, reference))
    assert abs(self_kid - control) < 1e-6, (self_kid, control)
    permutation_check = dict(gt_vs_same=self_kid, gt_vs_permuted=control,
        row_permutation_abs_delta=abs(self_kid-control))
    print(json.dumps(permutation_check))
    (OUT / 'kid_results.json').write_text(json.dumps(
        dict(protocol=dict(estimator='unbiased polynomial-kernel MMD^2', degree=3,
                gamma=1.0, coef0=1.0, feature_dim=2048,
                eval_reference='fixed 200-image GT; used for V5 allocation tuning',
                train_reference='random 4096 training images; fit diagnostic only'),
            results=results, permutation_check=permutation_check), indent=2))


def build_real_reference(n=4096, seed=7):
    train = list(csv.DictReader(
        (ROOT / 'assets/top8_clean_v5_train_20261128/train.csv').open(encoding='utf-8-sig')))
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(train), n, replace=False)
    rows = [train[int(i)] for i in picked]
    return real_features(rows, 'REAL4096')


def real_features(rows, tag):
    path = OUT / 'features' / f'{tag}.npz'
    paths = [r['image_path'] for r in rows]
    key = hashlib.sha256('\n'.join(paths).encode()).hexdigest()
    if path.exists():
        with np.load(path) as data:
            assert str(data['path_list_sha256']) == key
            return data['features']
    assert all(Path(p).is_file() for p in paths[:50]), f'sampled images missing for {tag}'
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.20)
    model = fid.build_feature_extractor('clean', device=torch.device('cuda'), use_dataparallel=False)
    array = fid.get_files_features(paths, model=model, num_workers=2, batch_size=8,
        device=torch.device('cuda'), mode='clean', verbose=False, description=tag)
    assert array.shape == (len(rows), 2048) and np.isfinite(array).all()
    np.savez(path, features=array, path_list_sha256=key)
    return array


def stratified_kid():
    train = list(csv.DictReader(
        (ROOT / 'assets/top8_clean_v5_train_20261128/train.csv').open(encoding='utf-8-sig')))
    rng = np.random.default_rng(7)
    picked = rng.choice(len(train), 4096, replace=False)
    subsets = {
        'train_real_only': [train[int(i)] for i in picked if train[int(i)]['dataset_group'] != 'flux'],
        'train_flux_only': [train[int(i)] for i in picked if train[int(i)]['dataset_group'] == 'flux'],
    }
    features = {name: real_features(rows, f'STRAT_{name}') for name, rows in subsets.items()}
    results = []
    for phase, step in RUNS:
        gen = np.load(OUT / 'features' / f'{phase}_{step}_individual_cpu.npz')['features']
        record = dict(phase=phase, step=step,
            **{f'kid_{name}': float(kid_unbiased(gen, ref)) for name, ref in features.items()})
        results.append(record)
        print(json.dumps(record), flush=True)
    (OUT / 'kid_stratified.json').write_text(json.dumps(
        dict(sizes={name: len(rows) for name, rows in subsets.items()}, results=results), indent=2))


if __name__ == '__main__':
    main()
    stratified_kid()
