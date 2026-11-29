"""Build the flux-full S4 pretrain set: all 124,486 Klein-cleaned rows (256px)."""
import copy
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('/root/Workspace/DiT')
SOURCE = ROOT / 'assets/top8_clean_v5_final2_20261128/train.csv'
IMAGES = ROOT / 'assets/flux-full/train256/train'
OUT = ROOT / 'assets/flux-full'
OLD_SPEC = ROOT / 'assets/top8_merged_v4_20261127/s4_top8_merged.json'
MAX_STEPS = 50000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ink_stats(path):
    gray = np.asarray(Image.open(path).convert('L'))
    return float((gray < 128).mean())


def main():
    with SOURCE.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        fields, rows = reader.fieldnames, list(reader)
    assert len(rows) == 124486, len(rows)
    for row in rows:
        prefix = 'flux_' if row['dataset_group'] == 'flux' else 'new_'
        target = IMAGES / row['calligrapher'] / row['script'] / row['character'] / f'{prefix}{row["img_id"]}.png'
        assert target.is_file(), target
        row['image_path'] = str(target)
        row['sample_weight'] = f'{1.0 / len(rows):.16e}'
        row['processing'] = 'klein_clean_full_20261129'
    slots = Counter(r['calligrapher'] + '/' + r['script'] for r in rows)
    with ThreadPoolExecutor(max_workers=32) as pool:
        inks = list(pool.map(ink_stats, [r['image_path'] for r in rows]))
    blanks = [r['img_id'] for r, ink in zip(rows, inks) if ink < 0.001]
    heavy = [r['img_id'] for r, ink in zip(rows, inks) if ink > 0.45]
    target_csv = OUT / 'train.csv'
    assert not target_csv.exists(), 'Refusing to overwrite existing train.csv'
    target_csv.parent.mkdir(exist_ok=True)
    with target_csv.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    spec = copy.deepcopy(json.loads(OLD_SPEC.read_text()))
    run = OUT / 'runs/S4_top8_flux_full'
    spec.update(arm='top8_flux_full_20261129', initialization='scratch',
                continues_identity=None, calibrate_gains=False)
    cfg = spec['config']
    cfg.update(data_csv=str(target_csv), latent_shards_dir=str(OUT / 'latents'),
               output=str(run), pair_fraction=0., max_steps=MAX_STEPS,
               lr_decay_steps=MAX_STEPS)
    spec['milestones'] = sorted({x for x in (100, 500, 1000, 2500, 5000, 10000,
                                             15000, 25000, 35000, 45000, MAX_STEPS)})
    spec['identity'] = dict(study='top8_flux_full_20261129', arm=spec['arm'],
                            config=copy.deepcopy(cfg), train_csv_sha256=sha(target_csv),
                            sampling='csv_uniform_v1', source_checkpoint_sha256=None,
                            contract=dict(global_batch=cfg['batch'], seed=cfg['seed'],
                                          max_steps=MAX_STEPS))
    (OUT / 'spec.json').write_text(json.dumps(spec, ensure_ascii=False, indent=2),
                                   encoding='utf-8')
    audit = dict(rows=len(rows), slots=dict(slots),
                 characters=len({r['character'] for r in rows}),
                 groups=dict(Counter(r['dataset_group'] for r in rows)),
                 ink_mean=float(np.mean(inks)), ink_p5=float(np.percentile(inks, 5)),
                 ink_p95=float(np.percentile(inks, 95)),
                 blank_ids=blanks[:20], blank_count=len(blanks),
                 heavy_ids=heavy[:20], heavy_count=len(heavy),
                 train_csv_sha256=sha(target_csv), source_csv_sha256=sha(SOURCE))
    (OUT / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2),
                                    encoding='utf-8')
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == '__main__':
    main()
