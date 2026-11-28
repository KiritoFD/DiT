"""Finalize the merged cohort without smoothing already-cleaned new images twice.

Run on the server after candidate_pass.py. All dispositions are explicit; review
flags are screening heuristics, never proof of broken or merged strokes.
"""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path('/root/Workspace/DiT')
SOURCE = ROOT / 'assets/top8_merged_v4_20261127/train_merged.csv'
CANDIDATES = ROOT / 'assets/top8_clean_v5_20261128/train_clean_v5.csv'
PROVENANCE = ROOT / 'assets/top8_clean_20261127/clean_dataset_v4.csv'
EVAL = ROOT / 'assets/remote96_eval_20261121/eval/eval_test200.csv'
META = ROOT / 'assets/top8_clean_v5_final2_20261128'
IMAGES = Path('/root/Workspace/jdj/top8_clean_v5_final2_20261128')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def fingerprint(path):
    with Image.open(path) as image:
        image.load()
        array = np.asarray(image.convert('L'))
    key = hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()
    return array, key


def inspect(job):
    index, row, candidate, provenance = job
    cv2.setNumThreads(1)
    item = dict(row, source_image_path=row['image_path'], order=index)
    reasons, review = [], []
    if float(row['sample_weight']) <= 0:
        reasons.append('zero_training_weight')
    if row['calligrapher'] in {'颜真卿', '欧阳询'} and row['script'] == '行':
        reasons.append('excluded_writer_script_yan_ou_xing')
    try:
        source = resolve(row['image_path'])
        before, source_hash = fingerprint(source)
        is_new = row['dataset_group'] == 'new'
        # Previously cleaned new images stay byte-identical; flux uses the unified
        # candidate pass. A missing candidate is an explicit failure, no fallback.
        selected = source if is_new else Path(candidate['clean_path']) if candidate else None
        if selected is None:
            raise ValueError('candidate_rejected_ink_ratio_or_error')
        array, pixel_hash = fingerprint(selected)
        if array.shape != (256, 256) or not np.isin(array, [0, 255]).all():
            raise ValueError('not_binary_256')
        ink = (array < 128).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
        areas = stats[1:, cv2.CC_STAT_AREA]
        ratio = float(ink.mean())
        width = float(cv2.distanceTransform(ink, cv2.DIST_L2, 3).max() * 2)
        if not .005 <= ratio <= .72:
            reasons.append('abnormal_ink_ratio')
        if count - 1 > 12:
            review.append('many_components_gt12')
        if width > 60:
            review.append('max_width_gt60')
        if provenance and provenance['source_author'] != row['calligrapher']:
            review.append('cross_writer_reassignment')
        if any(len(row[key].strip()) == 0 or any(ch in row[key] for ch in '/\\:*?"<>|')
               for key in ('calligrapher', 'script', 'character')):
            reasons.append('invalid_path_label')
        if len(row['character']) != 1:
            reasons.append('not_single_character')
        if not is_new and before.mean() == 255:
            reasons.append('blank_source')
        item.update(selected_source=str(selected), pixel_sha256=pixel_hash,
                    source_pixel_sha256=source_hash, ink_ratio=round(ratio, 6),
                    components=count-1, tiny_components_lt50=int((areas < 50).sum()),
                    max_stroke_width=round(width, 3),
                    original_author=provenance.get('source_author', row['calligrapher']),
                    original_works=provenance.get('works', ''),
                    processing='preserve_v4_bytes' if is_new else 'flux_v4_candidate')
    except Exception as exc:
        reasons.append(f'processing_error:{type(exc).__name__}:{exc}')
    item['reject_reasons'] = '|'.join(reasons)
    item['review_flags'] = '|'.join(review)
    return item


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    META.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    rows = read_csv(SOURCE)
    if len({r['img_id'] for r in rows}) != len(rows):
        raise ValueError('duplicate input IDs')
    candidates = {r['img_id']: r for r in read_csv(CANDIDATES)}
    provenance = {r['clean_path']: r for r in read_csv(PROVENANCE)}
    jobs = [(i, r, candidates.get(r['img_id']), provenance.get(r['image_path'], {}))
            for i, r in enumerate(rows)]
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for done, item in enumerate(pool.map(inspect, jobs, chunksize=64), 1):
            results.append(item)
            if done % 10000 == 0 or done == len(rows):
                print(f'inspected {done}/{len(rows)}', flush=True)
    # Only exact pixels are deduplicated, never similar-looking glyphs. Ambiguous
    # identical pixels assigned different labels are all quarantined.
    groups = defaultdict(list)
    for item in results:
        if 'pixel_sha256' in item:
            groups[item['pixel_sha256']].append(item)
    for items in groups.values():
        labels = {(r['calligrapher'], r['script'], r['character']) for r in items}
        if len(labels) > 1:
            for item in items:
                item['review_flags'] += '|exact_pixel_label_conflict'
        else:
            eligible = [r for r in items if not r['reject_reasons'] and not r['review_flags']]
            for item in eligible[1:]:
                item['reject_reasons'] = 'exact_duplicate_same_label'
    evaluation_ids, evaluation_hashes, missing_eval = set(), set(), []
    for row in read_csv(EVAL):
        evaluation_ids.add(row['img_id'])
        path = resolve(row['image_path'])
        if path.is_file():
            evaluation_hashes.add(fingerprint(path)[1])
        else:
            missing_eval.append(str(path))
    for item in results:
        if item['img_id'] in evaluation_ids or item.get('source_pixel_sha256') in evaluation_hashes:
            item['reject_reasons'] += '|eval200_exact_overlap'
        if item.get('pixel_sha256') in evaluation_hashes:
            item['reject_reasons'] += '|eval200_clean_exact_overlap'
        item['reject_reasons'] = item['reject_reasons'].strip('|')
        item['review_flags'] = item['review_flags'].strip('|')
        item['disposition'] = ('rejected' if item['reject_reasons'] else
                               'review' if item['review_flags'] else 'train')
    # Stable label-first names. Include cohort to preserve provenance and avoid
    # numeric-ID collisions when imported into another project.
    for item in results:
        if 'selected_source' not in item:
            continue
        rel = Path(item['disposition']) / item['calligrapher'] / item['script'] / item['character'] / (
            item['dataset_group'] + '_' + item['img_id'] + '.png')
        if 'invalid_path_label' in item['reject_reasons']:
            rel = Path('rejected') / (item['img_id'] + '.png')
        dest = IMAGES / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        src = Path(item['selected_source'])
        if dest.exists():
            if fingerprint(dest)[1] != item['pixel_sha256']:
                raise RuntimeError(f'different existing output {dest}')
        else:
            os.link(src, dest)
        item['image_path'] = str(dest)
        item['relative_path'] = rel.as_posix()
    fields = list(dict.fromkeys(k for item in results for k in item))
    for name, subset in [('manifest_all.csv', results),
                         ('train.csv', [r for r in results if r['disposition'] == 'train']),
                         ('review.csv', [r for r in results if r['disposition'] == 'review']),
                         ('rejected.csv', [r for r in results if r['disposition'] == 'rejected'])]:
        write_csv(META/name, subset, fields)
    summary = dict(input_rows=len(rows), dispositions=dict(Counter(r['disposition'] for r in results)),
                   source_csv=str(SOURCE), source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                   rule='preserve new v4; clean flux; physically isolate zero weights, conflicts and review flags',
                   reasons=dict(Counter(x for r in results for x in r['reject_reasons'].split('|') if x)),
                   flags=dict(Counter(x for r in results for x in r['review_flags'].split('|') if x)),
                   eval_scope='eval_test200 exact ID and grayscale pixel hash; not a full painting identity audit',
                   eval_rows=200, eval_hashes=len(evaluation_hashes), missing_eval_paths=missing_eval,
                   old_latents_valid=False, groups={})
    for group in ('flux', 'new'):
        part = [r for r in results if r['dataset_group'] == group]
        good = [r for r in part if r['disposition'] == 'train']
        summary['groups'][group] = dict(input=len(part), train=len(good),
            review=sum(r['disposition']=='review' for r in part),
            rejected=sum(r['disposition']=='rejected' for r in part),
            mean_components=float(np.mean([r['components'] for r in good])),
            mean_tiny_components=float(np.mean([r['tiny_components_lt50'] for r in good])))
    summary['by_writer_script'] = dict(Counter(r['calligrapher']+'/'+r['script']
                                              for r in results if r['disposition']=='train'))
    assert sum(summary['dispositions'].values()) == len(rows)
    (META/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
