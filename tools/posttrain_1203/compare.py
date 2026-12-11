"""Matched GPU endpoints; paired character-cluster intervals, not test-set claims."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

RAW = ('ssim', 'lpips', 'ink_iou', 'skel_iou', 'frag_ratio',
       'soft_ink_ratio', 'hole_pred', 'hole_gt', 'gt_soft_mass')
FIELDS = RAW[:7] + ('near_blank_rate', 'ink_abs_error', 'frag_abs_error', 'hole_abs_error')
LABELS = ('idx', 'set', 'char', 'script', 'calligrapher')
GROUPS = {'zero': (0, 0), '1-4': (1, 4), '5+': (5, float('inf'))}
CONTRASTS = (('control-parent', 'parent', 'control'),
             ('treatment-control', 'control', 'treatment'),
             ('treatment-parent', 'parent', 'treatment'))
GUARDS = {'lpips': ('increase', .005), 'skel_iou': ('decrease', .001),
          'near_blank_rate': ('increase', .01), 'ink_abs_error': ('increase', .05),
          'frag_abs_error': ('increase', .10), 'hole_abs_error': ('increase', .01)}


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        source = list(csv.DictReader(stream))
    rows = {}
    for row in source:
        image_id = int(row['img_id'])
        if image_id in rows:
            raise ValueError(f'Duplicate img_id={image_id}: {path}')
        for key in LABELS:
            if not row[key].strip():
                raise ValueError(f'Missing {key} for img_id={image_id}: {path}')
        row['idx'], row['step'] = int(row['idx']), int(row['step'])
        for key in RAW:
            row[key] = float(row[key])
            if not np.isfinite(row[key]):
                raise ValueError(f'Nonfinite {key} for img_id={image_id}: {path}')
        row['near_blank_rate'] = float(row['soft_ink_ratio'] < .1)
        row['ink_abs_error'] = abs(row['soft_ink_ratio'] - 1.)
        row['frag_abs_error'] = abs(row['frag_ratio'] - 1.)
        row['hole_abs_error'] = abs(row['hole_pred'] - row['hole_gt'])
        rows[image_id] = row
    if not rows or {r['idx'] for r in rows.values()} != set(range(len(rows))):
        raise ValueError(f'Expected nonempty unique contiguous idx values: {path}')
    return rows


def validate_pair(left, right):
    if set(left) != set(right):
        raise ValueError('Evaluation arms have different img_id sets')
    for image_id in left:
        for key in LABELS + ('gt_soft_mass', 'hole_gt'):
            if left[image_id][key] != right[image_id][key]:
                raise ValueError(f'Paired {key} differs at img_id={image_id}')


def validate_completion(path, rows, step):
    report = json.loads((path.parent/'complete.json').read_text(encoding='utf-8'))
    identity = report['identity']
    expected = dict(step=step, n=200, device='3090_gpu', ema=True, sampler='heun',
                    steps=50, cfg=1., eval_batch=16)
    if any(identity[key] != value for key, value in expected.items()):
        raise ValueError(f'Unexpected official GPU evaluation protocol: {path}')
    if len(rows) != identity['n'] or any(r['step'] != step for r in rows.values()):
        raise ValueError(f'Panel size or checkpoint step differs: {path}')
    if any(r['set'] != 'eval200fix' for r in rows.values()):
        raise ValueError(f'Unexpected evaluation set: {path}')
    if hashlib.sha256(path.read_bytes()).hexdigest() != report['metrics']['batch_sha256']:
        raise ValueError(f'CSV differs from completed evaluation: {path}')
    return identity


def paired(left, right, seed=20261203):
    validate_pair(left, right)
    if not left:
        return {}
    ids = sorted(left)
    chars = sorted({left[i]['char'] for i in ids})
    lookup = {char: index for index, char in enumerate(chars)}
    groups = np.asarray([lookup[left[i]['char']] for i in ids])
    delta = np.asarray([[right[i][m]-left[i][m] for m in FIELDS] for i in ids])
    sums = np.zeros((len(chars), len(FIELDS)), dtype=np.float64)
    np.add.at(sums, groups, delta)
    counts = np.bincount(groups, minlength=len(chars))
    draw = np.random.default_rng(seed).integers(len(chars), size=(5000, len(chars)))
    boot = sums[draw].sum(axis=1) / counts[draw].sum(axis=1, keepdims=True)
    bounds = np.quantile(boot, [.025, .975], axis=0)
    return {metric: dict(delta=float(delta[:, j].mean()), ci95=bounds[:, j].tolist(),
                         clusters=len(chars), n=len(ids)) for j, metric in enumerate(FIELDS)}


def metrics(rows):
    return {metric: float(np.mean([row[metric] for row in rows.values()])) for metric in FIELDS}


def decide(contrast):
    guards = {}
    for metric, (direction, margin) in GUARDS.items():
        low, high = contrast[metric]['ci95']
        adverse_low, adverse_high = (low, high) if direction == 'increase' else (-high, -low)
        guards[metric] = dict(adverse_direction=direction, margin=margin,
                              passed=bool(adverse_high <= margin),
                              clear_adverse=bool(adverse_low > margin))
    low, high = contrast['ink_iou']['ci95']
    candidate = low > 0 and all(g['passed'] for g in guards.values())
    regressed = high < 0 or any(g['clear_adverse'] for g in guards.values())
    return dict(status='improved' if candidate else ('regressed' if regressed else 'inconclusive'),
                primary='treatment-control Ink-IoU paired ci95 lower bound > 0',
                primary_pass=bool(low > 0), guards=guards, accepted_model=False,
                meaning='Engineering screening on reused diagnostic eval200; even improved is only a candidate.',
                pending=['GT and history image review for thickening/missing strokes',
                         'independent character/condition panel and style validation',
                         'additional training seed before a robust improvement claim'])


def main():
    parser = argparse.ArgumentParser()
    for name in ('parent', 'control', 'treatment', 'out'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--train-csv', type=Path, default=Path(
        '/root/Workspace/DiT/assets/flux-full/train_weighted_50k.csv'))
    args = parser.parse_args()
    paths = {name: getattr(args, name) for name in ('parent', 'control', 'treatment')}
    arms = {name: read(path) for name, path in paths.items()}
    identities = {name: validate_completion(paths[name], rows, 100000 if name == 'parent' else 103000)
                  for name, rows in arms.items()}
    protocol_keys = ('source_csv_sha256', 'n', 'device', 'ema', 'sampler',
                     'steps', 'cfg', 'eval_batch', 'noise')
    for name, rows in arms.items():
        validate_pair(arms['parent'], rows)
        if any(identities[name][key] != identities['parent'][key] for key in protocol_keys):
            raise ValueError(f'GPU/source/fixed-noise protocol differs in {name}')
    with args.train_csv.open(encoding='utf-8-sig', newline='') as stream:
        support = Counter((r['calligrapher'], r['script'], r['character']) for r in csv.DictReader(stream))
    slot_support = Counter()
    for (writer, script, _), count in support.items():
        slot_support[(writer, script)] += count
    for rows in arms.values():
        for row in rows.values():
            row['support'] = support[(row['calligrapher'], row['script'], row['char'])]
            row['slot_supported'] = slot_support[(row['calligrapher'], row['script'])] > 0
    contrasts = {label: paired(arms[left], arms[right]) for label, left, right in CONTRASTS}
    strata, stratified = {name: {} for name in arms}, {}
    for label, (low, high) in GROUPS.items():
        subsets = {name: {i: r for i, r in rows.items() if low <= r['support'] <= high}
                   for name, rows in arms.items()}
        for name, rows in subsets.items():
            strata[name][label] = dict(n=len(rows), metrics=metrics(rows) if rows else {})
        stratified[label] = {key: paired(subsets[left], subsets[right])
                             for key, left, right in CONTRASTS}
    slot_groups, slot_contrasts = {}, {}
    for zero_only in (False, True):
        for supported in (True, False):
            label = ('zero_' if zero_only else '') + ('supported_slot' if supported else 'unsupported_slot')
            subsets = {name: {i: r for i, r in rows.items()
                              if r['slot_supported'] == supported and (not zero_only or r['support'] == 0)}
                       for name, rows in arms.items()}
            slot_groups[label] = {name: dict(n=len(rows), metrics=metrics(rows) if rows else {})
                                  for name, rows in subsets.items()}
            slot_contrasts[label] = {key: paired(subsets[left], subsets[right])
                                     for key, left, right in CONTRASTS}
    eval_slots = Counter((r['calligrapher'], r['script']) for r in arms['parent'].values())
    coverage = [dict(writer=w, script=s, train_rows=slot_support[(w, s)], eval_rows=eval_slots[(w, s)])
                for w, s in sorted(set(slot_support) | set(eval_slots))]
    hard = []
    for image_id, row in arms['parent'].items():
        if (row['char'] in ('乘', '冠') and
                (row['calligrapher'], row['script']) == ('欧阳询', '楷')):
            hard.append(dict(img_id=image_id, idx=row['idx'], character=row['char'],
                             support=row['support'],
                             arms={name: {m: rows[image_id][m] for m in FIELDS} for name, rows in arms.items()}))
    if {row['character'] for row in hard} != {'乘', '冠'}:
        raise ValueError('Official hard-case panel lacks 欧阳询/楷/乘 or 冠')
    report = dict(
        protocol=dict(n=len(arms['parent']), bootstrap='5000 paired character-cluster percentile draws',
                      bootstrap_seed=20261203, estimand='sample-weighted panel mean; resample entire character clusters',
                      independent_test=False, sources={k: str(v) for k, v in paths.items()},
                      support_source=str(args.train_csv), evaluation_identities=identities,
                      slot_coverage=coverage,
                      intervals='Primary Ink-IoU prespecified; other intervals descriptive, no multiplicity correction.',
                      objective='target-derived foreground weights alter the training risk'),
        metric_definitions=dict(near_blank_rate='fraction with generated/GT soft ink mass < 0.10; not absolute whiteness',
                                ink_abs_error='per-image abs(soft_ink_ratio-1)',
                                frag_abs_error='per-image abs(frag_ratio-1); component ratio is not stroke correctness',
                                hole_abs_error='per-image abs(hole_pred-hole_gt); does not measure open broken strokes',
                                skel_iou='strict thresholded pixel skeleton IoU, not tolerant skeleton F1'),
        missing_evidence=['shift-tolerant skeleton F1/Chamfer absent from source CSV',
                          'independent style/character accuracy and multi-seed validation absent'],
        overall={name: metrics(rows) for name, rows in arms.items()}, support_groups=strata,
        contrasts=contrasts, support_contrasts=stratified, hard_cases=hard,
        slot_groups=slot_groups, slot_contrasts=slot_contrasts,
        decision=decide(contrasts['treatment-control']),
        interpretation='Diagnostic comparison only. Inspect GT and generated images; extra ink or fewer components alone is not success.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix+'.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(args.out)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
