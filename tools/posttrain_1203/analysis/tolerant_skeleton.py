"""CPU-only tolerance-aware skeleton diagnostics for matched eval200 PNGs."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from src.eval.metrics import _skeletonize

STEPS = {'parent': 100000, 'control': 103000, 'treatment': 103000}
PROTOCOL = {'n': 200, 'device': '3090_gpu', 'ema': True, 'sampler': 'heun',
            'steps': 50, 'cfg': 1.0, 'eval_batch': 16}
METRICS = ('skeleton_f1_tol2', 'skeleton_f1_tol4', 'symmetric_chamfer_px',
           'symmetric_chamfer_clipped_tol2_px', 'symmetric_chamfer_clipped_tol4_px')


def skeleton_metrics(pred, gt, tolerance):
    """Inputs are boolean ink skeletons; empty pairs receive zero F1 and diagonal penalty."""
    if pred.shape != gt.shape or pred.ndim != 2:
        raise ValueError(f'Expected matching 2D skeletons, got {pred.shape}/{gt.shape}')
    height, width = pred.shape
    diagonal = math.hypot(height-1, width-1)
    pred_empty, gt_empty = not bool(pred.any()), not bool(gt.any())
    if pred_empty and gt_empty:
        return dict(f1=1.0, chamfer_px=0.0, chamfer_clipped_px=0.0,
                    precision=1.0, recall=1.0,
                    empty_prediction=True, empty_gt=True)
    if pred_empty or gt_empty:
        return dict(f1=0.0, chamfer_px=diagonal,
                    chamfer_clipped_px=min(float(tolerance), diagonal),
                    precision=0.0, recall=0.0,
                    empty_prediction=pred_empty, empty_gt=gt_empty)
    distance_to_gt = distance_transform_edt(~gt)
    distance_to_pred = distance_transform_edt(~pred)
    precision = float(np.mean(distance_to_gt[pred] <= tolerance))
    recall = float(np.mean(distance_to_pred[gt] <= tolerance))
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    chamfer = (float(distance_to_gt[pred].mean()) +
               float(distance_to_pred[gt].mean()))/2
    clipped_chamfer = (float(np.minimum(distance_to_gt[pred], tolerance).mean()) +
                       float(np.minimum(distance_to_pred[gt], tolerance).mean()))/2
    return dict(f1=f1, chamfer_px=chamfer, chamfer_clipped_px=clipped_chamfer,
                precision=precision, recall=recall,
                empty_prediction=False, empty_gt=False)


def image_skeleton(path):
    with Image.open(path) as image:
        if image.size != (256, 256):
            raise ValueError(f'Expected256x256 PNG: {path}, {image.size}')
        gray = np.asarray(image.convert('L'), dtype=np.uint8)
    # Match src.eval.metrics.skel_iou: white is background, black is ink.
    return _skeletonize(gray.astype(np.float32)/255.0 < 0.5)


def read_manifest(directory, label, step):
    directory = directory.resolve()
    complete = json.loads((directory/'complete.json').read_text(encoding='utf-8'))
    identity = complete['identity']
    expected = dict(step=step, **PROTOCOL)
    for key, value in expected.items():
        if identity[key] != value:
            raise ValueError(f'{label}: evaluation protocol {key}={identity[key]!r}, expected {value!r}')
    path = directory/'eval_stdskel_batch.csv'
    if hashlib.sha256(path.read_bytes()).hexdigest() != complete['metrics']['batch_sha256']:
        raise ValueError(f'{label}: CSV differs from completed evaluation manifest')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 200 or len({int(row['img_id']) for row in rows}) != 200:
        raise ValueError(f'{label}: expected200 unique img_id rows')
    result = {}
    for row in rows:
        iid = int(row['img_id'])
        row['idx'], row['step'] = int(row['idx']), int(row['step'])
        if iid in result or row['step'] != step or row['set'] != 'eval200fix':
            raise ValueError(f'{label}: duplicate image or wrong step/set at {iid}')
        if any(not row[key].strip() for key in ('char', 'script', 'calligrapher')):
            raise ValueError(f'{label}: missing sample identity at {iid}')
        result[iid] = row
    if {row['idx'] for row in result.values()} != set(range(200)):
        raise ValueError(f'{label}: idx must cover0..199 exactly')
    return dict(label=label, root=directory,
                image_root=directory/'eval_samples_ctrl'/f'step{step:07d}'/'eval200fix',
                rows=result, identity=identity)


def bootstrap_delta(left, right, metric, seed):
    ids = sorted(left)
    characters = sorted({left[i]['char'] for i in ids})
    char_index = {char: index for index, char in enumerate(characters)}
    groups = np.asarray([char_index[left[i]['char']] for i in ids])
    delta = np.asarray([right[i][metric]-left[i][metric] for i in ids], dtype=np.float64)
    sums = np.bincount(groups, weights=delta, minlength=len(characters))
    counts = np.bincount(groups, minlength=len(characters))
    draw = np.random.default_rng(seed).integers(len(characters), size=(5000, len(characters)))
    samples = sums[draw].sum(axis=1)/counts[draw].sum(axis=1)
    return dict(delta=float(delta.mean()), ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
                clusters=len(characters), n=len(ids))


def analyze(parent_dir, control_dir, treatment_dir, train_csv, output):
    arms = {name: read_manifest(path, name, STEPS[name]) for name, path in
            (('parent', parent_dir), ('control', control_dir), ('treatment', treatment_dir))}
    base = arms['parent']
    for name, arm in arms.items():
        if set(arm['rows']) != set(base['rows']):
            raise ValueError(f'{name}: image ID set differs from parent')
        if any(arm['identity'][key] != base['identity'][key]
               for key in ('source_csv_sha256', 'n', 'device', 'ema', 'sampler', 'steps', 'cfg', 'eval_batch', 'noise')):
            raise ValueError(f'{name}: fixed evaluation contract differs from parent')
        for iid, row in base['rows'].items():
            other = arm['rows'][iid]
            if (row['idx'], row['char'], row['script'], row['calligrapher']) != (
                    other['idx'], other['char'], other['script'], other['calligrapher']):
                raise ValueError(f'{name}: paired sample identity differs for {iid}')

    with Path(train_csv).open(encoding='utf-8-sig', newline='') as stream:
        counts = Counter((row['calligrapher'], row['script'], row['character'])
                         for row in csv.DictReader(stream))
    slot_counts = Counter((writer, script) for writer, script, _ in counts)
    for arm in arms.values():
        for iid, row in arm['rows'].items():
            p = arm['image_root']/f'g{row["idx"]}.png'
            gt = arm['image_root']/f'gt{row["idx"]}.png'
            row['pred_skeleton'], row['gt_skeleton'] = image_skeleton(p), image_skeleton(gt)
            row['support'] = counts[(row['calligrapher'], row['script'], row['char'])]
            row['trained_slot'] = slot_counts[(row['calligrapher'], row['script'])] > 0
            for tol in (2, 4):
                score = skeleton_metrics(row['pred_skeleton'], row['gt_skeleton'], tol)
                row[f'skeleton_f1_tol{tol}'] = score['f1']
                row[f'symmetric_chamfer_clipped_tol{tol}_px'] = score['chamfer_clipped_px']
                if tol == 2:
                    row['symmetric_chamfer_px'] = score['chamfer_px']
    for iid, row in base['rows'].items():
        gt_path = base['image_root']/f'gt{row["idx"]}.png'
        with Image.open(gt_path) as image:
            gt_pixels = np.asarray(image.convert('RGB'))
        for name in ('control', 'treatment'):
            other = arms[name]['rows'][iid]
            with Image.open(arms[name]['image_root']/f'gt{other["idx"]}.png') as image:
                if not np.array_equal(gt_pixels, np.asarray(image.convert('RGB'))):
                    raise ValueError(f'{name}: GT pixels differ at img_id={iid}')

    for arm in arms.values():
        arm['mean'] = {metric: float(np.mean([r[metric] for r in arm['rows'].values()]))
                       for metric in METRICS}
        arm['empty_skeleton_counts'] = dict(
            generated=sum(not row['pred_skeleton'].any() for row in arm['rows'].values()),
            ground_truth=sum(not row['gt_skeleton'].any() for row in arm['rows'].values()),
            both=sum(not row['pred_skeleton'].any() and not row['gt_skeleton'].any()
                     for row in arm['rows'].values()))
    contrasts = {metric: bootstrap_delta(arms['control']['rows'], arms['treatment']['rows'], metric, 1435+i)
                 for i, metric in enumerate(METRICS)}
    groups = {}
    for label, predicate in (('zero', lambda n: n == 0), ('1-4', lambda n: 1 <= n <= 4),
                             ('5+', lambda n: n >= 5)):
        ids = [iid for iid, row in base['rows'].items() if predicate(row['support'])]
        groups[label] = dict(n=len(ids), metrics={})
        for name, arm in arms.items():
            groups[label]['metrics'][name] = {metric: float(np.mean([arm['rows'][iid][metric] for iid in ids]))
                                               for metric in METRICS} if ids else {}
        groups[label]['treatment_minus_control'] = (
            {metric: bootstrap_delta({iid: arms['control']['rows'][iid] for iid in ids},
                                     {iid: arms['treatment']['rows'][iid] for iid in ids},
                                     metric, 1500+i)
             for i, metric in enumerate(METRICS)} if ids else {})

    for label, inside in (('zero_trained_slot', True), ('zero_untrained_slot', False)):
        ids = [iid for iid, row in base['rows'].items()
               if row['support'] == 0 and row['trained_slot'] is inside]
        groups[label] = dict(n=len(ids), metrics={})
        for name, arm in arms.items():
            groups[label]['metrics'][name] = {metric: float(np.mean([arm['rows'][iid][metric] for iid in ids]))
                                               for metric in METRICS} if ids else {}
        groups[label]['treatment_minus_control'] = (
            {metric: bootstrap_delta({iid: arms['control']['rows'][iid] for iid in ids},
                                     {iid: arms['treatment']['rows'][iid] for iid in ids},
                                     metric, 1600+i)
             for i, metric in enumerate(METRICS)} if ids else {})

    report = dict(protocol=dict(size=256, threshold=0.5, tolerances_px=[2, 4],
                                distance='Euclidean pixel distance; no affine/translation registration',
                                source_image_hashing=False,
                                bootstrap='5000 paired character-cluster percentile draws',
                                empty_skeleton='both empty: F1=1 and Chamfer=0; only one empty: F1=0 and Chamfer=256px image diagonal',
                                diagnostic_only=True, independent_test=False,
                                definitions=dict(f1='harmonic mean of skeleton precision/recall; match iff nearest opposite skeleton pixel distance <= tolerance',
                                                 chamfer='mean of both directional nearest-skeleton distances in pixels')),
                    overall={name: arm['mean'] for name, arm in arms.items()},
                    empty_skeleton_counts={name: arm['empty_skeleton_counts'] for name, arm in arms.items()},
                    treatment_minus_control=contrasts, support_groups=groups)
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix('.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['img_id', 'idx', 'character', 'calligrapher', 'script', 'support']+
                                [f'{arm}_{metric}' for arm in arms for metric in METRICS] +
                                [f'{arm}_pred_empty' for arm in arms] +
                                [f'{arm}_gt_empty' for arm in arms])
        writer.writeheader()
        for iid, row in base['rows'].items():
            writer.writerow(dict(img_id=iid, idx=row['idx'], character=row['char'],
                                 calligrapher=row['calligrapher'], script=row['script'], support=row['support'],
                                 **{f'{arm}_{metric}': arms[arm]['rows'][iid][metric]
                                    for arm in arms for metric in METRICS},
                                 **{f'{arm}_pred_empty': not arms[arm]['rows'][iid]['pred_skeleton'].any()
                                    for arm in arms},
                                 **{f'{arm}_gt_empty': not arms[arm]['rows'][iid]['gt_skeleton'].any()
                                    for arm in arms}))
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--treatment', type=Path, required=True)
    parser.add_argument('--train-csv', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.parent, args.control, args.treatment,
                             args.train_csv, args.out), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
