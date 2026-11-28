"""Unified topology-aware cleaning for the exact merged S4 training CSV.

It applies the existing conservative v4 image cleaner to both legacy flux and
new cleaned rows, writes a label-first tree, and records before/after topology
metrics without silently dropping valid glyphs.
"""
import csv
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[0] / 'binary_clean'))
from clean_v4_130k import strong_clean_v4_arr

ROOT = Path('/root/Workspace/DiT')
TRAIN_CSV = ROOT / 'assets/top8_merged_v4_20261127/train_merged.csv'
OUT_ROOT = Path('/root/Workspace/jdj/top8_binary_clean_v5_merged')
OUT_IMAGES = OUT_ROOT / 'images'
OUT_META = ROOT / 'assets/top8_clean_v5_20261128'
WORKERS = int(os.environ.get('CLEAN_WORKERS', '8'))


def topology(a):
    ink = (a < 128).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n > 1 else np.empty(0, dtype=np.int64)
    ys, xs = np.where(ink)
    if len(ys):
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        margins = [bbox[0], bbox[1], 255 - bbox[2], 255 - bbox[3]]
    else:
        margins = [256, 256, 256, 256]
    max_width = float(cv2.distanceTransform(ink, cv2.DIST_L2, 3).max() * 2.0) if ink.any() else 0.0
    return {
        'ink_ratio': round(float(ink.mean()), 6),
        'components': int(n - 1),
        'tiny_components_lt50': int((areas < 50).sum()),
        'small_components_lt100': int((areas < 100).sum()),
        'max_component': int(areas.max()) if len(areas) else 0,
        'max_stroke_width': round(max_width, 3),
        'min_margin': int(min(margins)),
    }


def clean_one(job):
    idx, row = job
    src = Path(row['image_path'])
    if not src.is_absolute():
        src = ROOT / src
    writer = row['calligrapher'].strip()
    script = row['script'].strip()
    character = row['character'].strip()
    group = row['dataset_group'].strip()
    img_id = row['img_id'].strip()
    rel = Path('images') / writer / script / character / f'{group}_{img_id}.png'
    dst = OUT_IMAGES / rel.relative_to('images')
    try:
        with Image.open(src) as im:
            before_arr = np.asarray(im.convert('L'))
        before = topology(before_arr)
        out, err = strong_clean_v4_arr(str(src))
        if err or out is None:
            return {'idx': idx, 'ok': False, 'error': err or 'empty', 'source': str(src), 'relative_path': rel.as_posix()}
        after = topology(out)
        flags = []
        if after['tiny_components_lt50']:
            flags.append('tiny_components')
        if after['components'] > 12:
            flags.append('many_components')
        if after['max_stroke_width'] > 60:
            flags.append('thick_stroke')
        if after['min_margin'] < 1:
            flags.append('touches_border')
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out, mode='L').save(dst, compress_level=1)
        return {
            'idx': idx, 'ok': True, 'error': '', 'source': str(src),
            'relative_path': rel.as_posix(), 'clean_path': str(dst),
            'img_id': img_id, 'calligrapher': writer, 'script': script,
            'character': character, 'dataset_group': group, 'source_kind': row['source'],
            'before': before, 'after': after, 'review_flags': '|'.join(flags),
        }
    except Exception as exc:
        return {'idx': idx, 'ok': False, 'error': repr(exc), 'source': str(src), 'relative_path': rel.as_posix()}


def main():
    OUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUT_META.mkdir(parents=True, exist_ok=True)
    with TRAIN_CSV.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    print(f'rows={len(rows)} workers={WORKERS} output={OUT_ROOT}', flush=True)
    t0 = time.time(); results = []; errors = Counter(); reviews = Counter()
    jobs = list(enumerate(rows))
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for done, result in enumerate(pool.map(clean_one, jobs, chunksize=32), 1):
            results.append(result)
            if not result['ok']:
                errors[result.get('error','error').split(':')[0]] += 1
            else:
                for flag in result['review_flags'].split('|') if result['review_flags'] else []:
                    reviews[flag] += 1
            if done % 5000 == 0 or done == len(rows):
                dt = time.time() - t0
                print(f'{done}/{len(rows)} rate={done/max(dt,1e-6):.1f}/s errors={sum(errors.values())} review_rows={sum(reviews.values())}', flush=True)
    results.sort(key=lambda x: x['idx'])
    clean_rows = [r for r in results if r['ok']]
    fields = ['relative_path','clean_path','img_id','calligrapher','script','character','dataset_group','source_kind','review_flags','before_ink_ratio','after_ink_ratio','before_components','after_components','before_tiny_components_lt50','after_tiny_components_lt50','before_small_components_lt100','after_small_components_lt100','before_max_stroke_width','after_max_stroke_width','before_min_margin','after_min_margin']
    out_csv = OUT_META / 'train_clean_v5.csv'
    with out_csv.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in clean_rows:
            b, a = r['before'], r['after']
            w.writerow({'relative_path':r['relative_path'],'clean_path':r['clean_path'],'img_id':r['img_id'],'calligrapher':r['calligrapher'],'script':r['script'],'character':r['character'],'dataset_group':r['dataset_group'],'source_kind':r['source_kind'],'review_flags':r['review_flags'],'before_ink_ratio':b['ink_ratio'],'after_ink_ratio':a['ink_ratio'],'before_components':b['components'],'after_components':a['components'],'before_tiny_components_lt50':b['tiny_components_lt50'],'after_tiny_components_lt50':a['tiny_components_lt50'],'before_small_components_lt100':b['small_components_lt100'],'after_small_components_lt100':a['small_components_lt100'],'before_max_stroke_width':b['max_stroke_width'],'after_max_stroke_width':a['max_stroke_width'],'before_min_margin':b['min_margin'],'after_min_margin':a['min_margin']})
    audit = {'input_rows':len(rows),'clean_rows':len(clean_rows),'dropped_rows':len(rows)-len(clean_rows),'errors':dict(errors),'review_flags':dict(reviews),'workers':WORKERS,'elapsed_seconds':round(time.time()-t0,2),'output_root':str(OUT_ROOT),'csv':str(out_csv),'by_group':{}}
    for group in sorted(set(r['dataset_group'] for r in clean_rows)):
        part=[r for r in clean_rows if r['dataset_group']==group]
        audit['by_group'][group]={'rows':len(part),'avg_before_components':round(float(np.mean([r['before']['components'] for r in part])),4),'avg_after_components':round(float(np.mean([r['after']['components'] for r in part])),4),'avg_before_tiny':round(float(np.mean([r['before']['tiny_components_lt50'] for r in part])),4),'avg_after_tiny':round(float(np.mean([r['after']['tiny_components_lt50'] for r in part])),4),'avg_before_ink_ratio':round(float(np.mean([r['before']['ink_ratio'] for r in part])),6),'avg_after_ink_ratio':round(float(np.mean([r['after']['ink_ratio'] for r in part])),6)}
    (OUT_META/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT_META/'README.md').write_text('# Unified S4 v5 cleaned training set\n\nThe source is the exact `train_merged.csv` used by S4 v4. Both legacy flux and new rows pass through the same v4 conservative cleaner. `train_clean_v5.csv` preserves before/after topology metrics and review flags.\n',encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False), flush=True)

if __name__ == '__main__': main()
