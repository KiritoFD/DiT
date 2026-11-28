"""Build the pure-clean S4 pretrain set: Klein-cleaned orig rows + existing flux rows."""
import copy
import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('/root/Workspace/DiT')
SOURCE = ROOT / 'assets/top8_clean_v5_final2_20261128/train.csv'
BASE = ROOT / 'assets/half_pretrain_20261129'
MANIFEST = BASE / 'orig_cleaned_train256_manifest.json'
OUT = ROOT / 'assets/top8_pure_clean_20261129'
OLD_SPEC = ROOT / 'assets/top8_merged_v4_20261127/s4_top8_merged.json'
MAX_STEPS = 50000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ink_stats(path):
    gray = np.asarray(Image.open(path).convert('L'))
    ink = gray < 128
    return float(ink.mean())


def pixel_fingerprint(path):
    gray = np.asarray(Image.open(path).convert('L'))
    return hashlib.sha256(str(gray.shape).encode() + gray.tobytes()).hexdigest()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def main():
    OUT.mkdir(exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    assert len(manifest) == 57170
    with SOURCE.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        fields, rows = reader.fieldnames, list(reader)
    by_id = {r['img_id']: r for r in rows}
    assert len(by_id) == len(rows) == 124486
    cleaned = []
    for m in manifest:
        row = dict(by_id[m['img_id']])
        assert row['dataset_group'] == 'new', m['img_id']
        assert (row['calligrapher'], row['script'], row['character']) == \
            (m['calligrapher'], m['script'], m['character']), m['img_id']
        target = BASE / 'cleaned256' / m['rel']
        assert target.is_file() and sha(target) == m['sha256'], m['img_id']
        row['image_path'] = str(target)
        row['pixel_sha256'] = pixel_fingerprint(target)
        row['processing'] = 'klein_clean_20261129'
        row['sample_weight'] = f'{1.0 / (len(manifest) + 11214):.16e}'
        cleaned.append(row)
    flux = []
    for row in rows:
        if row['dataset_group'] == 'flux':
            item = dict(row)
            item['sample_weight'] = f'{1.0 / (len(manifest) + 11214):.16e}'
            flux.append(item)
    assert len(flux) == 11214
    assert not {r['img_id'] for r in cleaned} & {r['img_id'] for r in flux}
    final = cleaned + flux
    slots = Counter(r['calligrapher'] + '/' + r['script'] for r in final)
    allowed = set(slots)
    excluded = {'颜真卿/行', '欧阳询/行'}
    assert not excluded & allowed, excluded & allowed
    stats = {}
    with ThreadPoolExecutor(max_workers=32) as pool:
        inks = list(pool.map(ink_stats, [r['image_path'] for r in cleaned]))
    blanks = [r['img_id'] for r, ink in zip(cleaned, inks) if ink < 0.001]
    heavy = [r['img_id'] for r, ink in zip(cleaned, inks) if ink > 0.45]
    target = OUT / 'train.csv'
    assert not target.exists(), 'Refusing to overwrite existing train.csv'
    with target.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(final)
    spec = copy.deepcopy(json.loads(OLD_SPEC.read_text()))
    run = OUT / 'runs/S4_top8_pure_clean'
    spec.update(arm='top8_pure_clean_20261129', initialization='scratch',
                continues_identity=None, calibrate_gains=False)
    cfg = spec['config']
    cfg.update(data_csv=str(target), latent_shards_dir=str(OUT / 'latents'),
               output=str(run), pair_fraction=0., max_steps=MAX_STEPS,
               lr_decay_steps=MAX_STEPS)
    spec['milestones'] = sorted({x for x in (100, 500, 1000, 2500, 5000, 10000,
                                             15000, 25000, 35000, 45000, MAX_STEPS)})
    spec['identity'] = dict(study='top8_pure_clean_20261129', arm=spec['arm'],
                            config=copy.deepcopy(cfg), train_csv_sha256=sha(target),
                            sampling='csv_uniform_v1', source_checkpoint_sha256=None,
                            contract=dict(global_batch=cfg['batch'], seed=cfg['seed'],
                                          max_steps=MAX_STEPS))
    (OUT / 'spec.json').write_text(json.dumps(spec, ensure_ascii=False, indent=2),
                                   encoding='utf-8')
    audit = dict(rows=len(final), cleaned_rows=len(cleaned), flux_rows=len(flux),
                 slots=dict(slots), characters=len({r['character'] for r in final}),
                 cleaned_ink_mean=float(np.mean(inks)),
                 cleaned_ink_p5=float(np.percentile(inks, 5)),
                 cleaned_ink_p95=float(np.percentile(inks, 95)),
                 blank_ids=blanks[:20], blank_count=len(blanks),
                 heavy_ids=heavy[:20], heavy_count=len(heavy),
                 train_csv_sha256=sha(target),
                 source_csv_sha256=sha(SOURCE), manifest_rows=len(manifest))
    (OUT / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2),
                                    encoding='utf-8')
    font = ImageFont.truetype(str(ROOT / 'tools/fonts/candidate_fonts/simfang.ttf'), 18)
    sample = cleaned[::len(cleaned) // 31][:32]
    sheet = Image.new('RGB', (2 * 262, 8 * 286), '#e8e8e8')
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(sample):
        x, y = (index % 2) * 262, (index // 2) * 286
        before = Image.open(resolve(row['source_image_path'])).convert('RGB').resize((256, 256))
        after = Image.open(row['image_path']).convert('RGB')
        sheet.paste(before, (x, y + 24))
        sheet.paste(after, (x + 4, y + 24))
        draw.text((x, y), f"{row['calligrapher']}/{row['script']} {row['character']} #{row['img_id']}",
                  fill='black', font=font)
    sheet.save(OUT / 'comparison_sheet.png')
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == '__main__':
    main()
