"""Paired, character-cluster bootstrap for the 100k / 103k support-sampler pilot."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path('/root/Workspace/DiT')
BASE = ROOT / 'assets/flux-full'
TRAIN_CSV = BASE / 'train_weighted_50k.csv'
METRICS = ('ssim', 'lpips', 'ink_iou', 'skel_iou', 'frag_ratio', 'soft_ink_ratio')
GROUPS = {'zero': (0, 0), 'low_1_4': (1, 4), 'high_5_plus': (5, None)}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def train_support():
    counts = Counter()
    for row in read_csv(TRAIN_CSV):
        counts[(row['calligrapher'], row['script'], row['character'])] += 1
    return counts


def eval_rows(path, support):
    rows = read_csv(path)
    out = {}
    for row in rows:
        key = (row['calligrapher'], row['script'], row.get('char', row.get('character', '')))
        try:
            metrics = {name: float(row[name]) for name in METRICS}
        except (KeyError, ValueError) as exc:
            raise ValueError(f'Invalid metric row in {path}: {row}') from exc
        character = row.get('char', row.get('character', ''))
        metrics.update(img_id=int(row['img_id']), idx=int(row['idx']), character=character,
                       writer=row['calligrapher'], script=row['script'], support=support[key])
        if metrics['img_id'] in out:
            raise ValueError(f'Duplicate img_id in {path}: {metrics["img_id"]}')
        out[metrics['img_id']] = metrics
    return out


def summarize(rows):
    return {metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS}


def bootstrap_delta(left, right, metric, *, iterations=5000, seed=20261201):
    if set(left) != set(right):
        raise ValueError('Arms do not have identical img_id sets')
    chars = sorted({left[key]['character'] for key in left})
    by_char = {char: [key for key in left if left[key]['character'] == char]
               for char in chars}
    differences = np.asarray([right[key][metric] - left[key][metric]
                              for key in sorted(left)], dtype=np.float64)
    char_to_group = {char: i for i, char in enumerate(chars)}
    image_char_group = np.asarray([char_to_group[left[key]['character']]
                                   for key in sorted(left)], dtype=np.int64)
    group_indices = [np.flatnonzero(image_char_group == i) for i in range(len(chars))]
    rng = np.random.default_rng(seed)
    values = np.empty(iterations, dtype=np.float64)
    for draw in range(iterations):
        sampled = rng.choice(chars, size=len(chars), replace=True)
        sampled_groups = [char_to_group[char] for char in sampled]
        ids = np.concatenate([group_indices[index] for index in sampled_groups])
        values[draw] = differences[ids].mean()
    delta = float(differences.mean())
    return dict(delta=delta, ci95=[float(x) for x in np.quantile(values, [.025, .975])],
                bootstrap='character-cluster paired', clusters=len(chars), n=len(left))


def grouped(rows):
    result = {}
    for name, (lo, hi) in GROUPS.items():
        if hi == 0:
            subset = [row for row in rows.values() if row['support'] == 0]
        else:
            subset = [row for row in rows.values()
                      if row['support'] >= lo and (hi is None or row['support'] <= hi)]
        result[name] = dict(n=len(subset), metrics=summarize(subset) if subset else {})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', type=Path, default=BASE/'support_ab/eval_100k/eval_stdskel_batch.csv')
    parser.add_argument('--control', type=Path, default=BASE/'support_ab/eval_control_103k/eval_stdskel_batch.csv')
    parser.add_argument('--treatment', type=Path, default=BASE/'support_ab/eval_sqrt_103k/eval_stdskel_batch.csv')
    parser.add_argument('--out', type=Path, default=BASE/'support_ab/results.json')
    args = parser.parse_args()
    support = train_support()
    if not args.out.parent.is_dir():
        args.out.parent.mkdir(parents=True, exist_ok=True)
    data = {name: eval_rows(path, support) for name, path in
            (('100k', args.baseline), ('control_103k', args.control),
             ('sqrt_103k', args.treatment))}
    reference = data['100k']
    for name, rows in data.items():
        if set(rows) != set(reference):
            raise ValueError(f'{name} eval does not align exactly with 100k img_id panel')
        for image_id in reference:
            if rows[image_id]['support'] != reference[image_id]['support']:
                raise ValueError(f'Support stratum mismatch at img_id={image_id}')

    paired = {}
    for contrast, left_name, right_name in (('control_minus_100k', '100k', 'control_103k'),
                                            ('sqrt_minus_control', 'control_103k', 'sqrt_103k'),
                                            ('sqrt_minus_100k', '100k', 'sqrt_103k')):
        left, right = data[left_name], data[right_name]
        paired[contrast] = {
            metric: bootstrap_delta(left, right, metric, seed=20261201+i)
            for i, metric in enumerate(METRICS)
        }

    stratified = {}
    for name, rows in data.items():
        stratified[name] = grouped(rows)
    hard_cases = []
    for row in data['100k'].values():
        if (row['writer'], row['script'], row['character']) in (
                ('欧阳询', '楷', '乘'), ('欧阳询', '楷', '冠')):
            hard_cases.append(dict(img_id=row['img_id'], writer=row['writer'], script=row['script'],
                                   character=row['character'], support=row['support'],
                                   arms={name: {m: data[name][row['img_id']][m] for m in METRICS}
                                         for name in data}))
    result = dict(protocol=dict(panel='eval_test200', n=len(reference),
                                support_source=str(TRAIN_CSV),
                                bootstrap_iterations=5000,
                                independent_test=False),
                   overall={name: summarize(list(rows.values())) for name, rows in data.items()},
                   support_groups=stratified, paired_bootstrap=paired,
                   hard_cases=hard_cases)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
