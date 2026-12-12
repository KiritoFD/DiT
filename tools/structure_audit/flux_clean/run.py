"""Two-view, alias-restricted STD audit. Training assets remain immutable."""
import argparse
import csv
import json
import multiprocessing as mp
import os
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_dilation
from skimage.morphology import skeletonize


BANK = {}
ROWS = []
MASTER = []
STD_ROOT = None
BY_SCRIPT = {}
FEATURES = {}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def shape(gray, bright=False):
    ink = gray >= 128 if bright else gray < 128
    if not ink.any():
        return None
    # Fit the filled ink before skeletonization, preserving diagonal thin strokes.
    cumulative_x = np.cumsum(ink.sum(0))
    cumulative_y = np.cumsum(ink.sum(1))
    x0, x1 = np.searchsorted(cumulative_x, [.005*ink.sum(), .995*ink.sum()])
    y0, y1 = np.searchsorted(cumulative_y, [.005*ink.sum(), .995*ink.sum()])
    crop = ink[y0:y1+1, x0:x1+1].astype(np.float32)
    ratio = 96/max(crop.shape)
    height, width = max(1, round(crop.shape[0]*ratio)), max(1, round(crop.shape[1]*ratio))
    resized = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((128, 128), np.float32)
    top, left = (128-height)//2, (128-width)//2
    canvas[top:top+height, left:left+width] = resized
    mask = canvas >= .35
    skeleton = skeletonize(mask)
    if not skeleton.any():
        return None
    feature = np.concatenate([cv2.resize(canvas, (side, side), interpolation=cv2.INTER_AREA).ravel()
                              for side in (8, 16)])
    feature /= max(np.linalg.norm(feature), 1e-8)
    return skeleton, binary_dilation(skeleton, iterations=2), feature


def similarity(query, reference):
    if query is None or reference is None:
        return (0., 0., 0., 0.)
    skeleton, dilated, feature = query
    target, target_dilated, target_feature = reference
    intersection = np.count_nonzero(skeleton & target)
    union = np.count_nonzero(skeleton | target)
    precision = np.count_nonzero(skeleton & target_dilated)/skeleton.sum()
    recall = np.count_nonzero(target & dilated)/target.sum()
    tolerant_f1 = 2*precision*recall/max(precision+recall, 1e-8)
    cosine = float(feature @ target_feature)
    return intersection/max(union, 1), tolerant_f1, cosine, .6*tolerant_f1+.4*cosine


def load_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def process(row_id):
    row, source = ROWS[row_id], MASTER[row_id]
    sid, current = row['script_id'], row['character']
    flux = shape(load_gray(source['cleaned_path']))
    raw = shape(load_gray(row['image_path']))
    aliases = json.loads(source['jdj_chars_json']) if source['jdj_chars_json'] else []
    pool = BY_SCRIPT[sid]
    raw_neighbors = sorted(pool, key=lambda char: float(raw[2] @ FEATURES[sid][char]), reverse=True)[:24] if raw else []
    flux_neighbors = sorted(pool, key=lambda char: float(flux[2] @ FEATURES[sid][char]), reverse=True)[:24] if flux else []
    candidates = sorted({current, *aliases, *raw_neighbors, *flux_neighbors})
    scores = []
    for char in candidates:
        if (sid, char) not in BANK:
            continue
        flux_values = similarity(flux, BANK[sid, char])
        raw_values = similarity(raw, BANK[sid, char])
        scores.append((char, flux_values, raw_values))
    current_entry = next(entry for entry in scores if entry[0] == current)
    non_equivalent = lambda char: char != current and char not in aliases
    alias_best = max((entry for entry in scores if entry[0] in aliases and entry[0] != current),
                     key=lambda entry: (entry[1][3]+entry[2][3])/2, default=current_entry)
    flux_best = max((entry for entry in scores if non_equivalent(entry[0])),
                    key=lambda entry: entry[1][3], default=current_entry)
    raw_best = max((entry for entry in scores if non_equivalent(entry[0])),
                   key=lambda entry: entry[2][3], default=current_entry)
    best_shared = next((entry for entry in scores if entry[0] == flux_best[0]), current_entry)
    flux_gain = flux_best[1][3] - current_entry[1][3]
    raw_gain = best_shared[2][3] - current_entry[2][3]
    cross = similarity(raw, flux)
    status = 'retain_unverified'
    if flux_best[0] == raw_best[0] == current:
        status = 'two_view_current'
    if flux_best[0] != current and raw_best[0] != current:
        if flux_best[0] == raw_best[0] and flux_gain >= .08 and raw_gain >= .08 and flux_best[1][3] >= .60 and best_shared[2][3] >= .60:
            status = 'review_consensus_candidate'
        elif flux_best[0] == raw_best[0]:
            status = 'low_margin_consensus'
        else:
            status = 'raw_flux_disagree'
    if (len(set(aliases)) > 1 and flux_best[0] == current and raw_best[0] == current):
        status = 'review_simplified_traditional_variant'
    if cross[1] < .55 or cross[2] < .70:
        status = 'review_pipeline_disagreement'
    if flux is None or raw is None:
        status = 'review_empty'
    return dict(row_id=row_id, img_id=row['img_id'], character=current, script_id=sid,
                script=row['script'], writer=row['calligrapher'], status=status,
                best_flux=flux_best[0], best_raw=raw_best[0], flux_gain=flux_gain, raw_gain=raw_gain,
                current_flux_iou=current_entry[1][0], current_flux_f1=current_entry[1][1],
                current_flux_cosine=current_entry[1][2], current_flux_score=current_entry[1][3],
                current_raw_score=current_entry[2][3], best_flux_score=flux_best[1][3],
                best_raw_score=best_shared[2][3], crossview_f1=cross[1], crossview_cosine=cross[2],
                alias_candidate=alias_best[0], alias_flux_score=alias_best[1][3],
                alias_raw_score=alias_best[2][3],
                candidates=len(scores), source_aliases='|'.join(aliases))


def main():
    global ROWS, MASTER, STD_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    begun = time.monotonic()
    ROWS = read_csv('runs/pred_bias_1212/raw_binary_v2/train_corrected.csv')
    MASTER = read_csv('data_audit/manifests/master.csv')
    assert len(ROWS) == len(MASTER) == 124486
    assert all(row['img_id'] == source['img_id'] for row, source in zip(ROWS, MASTER, strict=True))
    config = json.loads(Path('tools/pred_bias/binary/train/s4.json').read_text())
    STD_ROOT = Path(config['std_soft_root'])
    used = set()
    for row, source in zip(ROWS, MASTER, strict=True):
        aliases = json.loads(source['jdj_chars_json']) if source['jdj_chars_json'] else []
        used.update((row['script_id'], char) for char in [row['character'], *aliases])
    for entry in read_csv(STD_ROOT/'index.csv'):
        key = entry['script_id'], entry['character']
        BANK[key] = shape(load_gray(STD_ROOT/entry['path']), bright=True)
        if key in used and BANK[key] is None:
            raise ValueError(f"Used STD has empty skeleton {key}")
        BY_SCRIPT.setdefault(entry['script_id'], []).append(entry['character'])
        FEATURES.setdefault(entry['script_id'], {})[entry['character']] = BANK[key][2]
    assert all((row['script_id'], row['character']) in BANK for row in ROWS)
    args.out.mkdir(parents=True, exist_ok=True)
    total = min(args.limit or len(ROWS), len(ROWS))
    results = []
    with mp.get_context('fork').Pool(args.workers) as pool:
        for done, record in enumerate(pool.imap_unordered(process, range(total), chunksize=32), 1):
            results.append(record)
            if done % 5000 == 0:
                elapsed = time.monotonic()-begun
                print(json.dumps(dict(done=done, total=total, seconds=round(elapsed, 1),
                                      eta_s=round(elapsed/done*(total-done)))), flush=True)
    results.sort(key=lambda record: record['row_id'])
    with (args.out/'audit.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)
    summary = dict(rows=total, workers=args.workers, seconds=time.monotonic()-begun,
                   std_root=str(STD_ROOT.resolve()), statuses=dict(Counter(row['status'] for row in results)),
                   metric='128px ink fit, strict skeleton IoU and 2px tolerant skeleton F1, grid cosine',
                   score='.6*tolerant_f1 + .4*grid_cosine',
                   automatic_relabels=0, reason='Candidates require independent visual review')
    (args.out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
