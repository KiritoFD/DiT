"""Join local training rows to polarity-normalized STD without changing sources."""
import argparse
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def prepare(root: Path, run: Path) -> None:
    source = root / 'assets/flux-full/train.csv'
    std_root = root / 'assets/top8_merged_v4_20261127/std_bbox64'
    with source.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    with (std_root / 'index.csv').open(encoding='utf-8-sig') as stream:
        standards = {(r['script_id'], r['character']): r['path']
                     for r in csv.DictReader(stream)}
    out = run / 'cache'
    out.mkdir(parents=True, exist_ok=True)
    normalized = out / 'std_white128'
    normalized.mkdir(exist_ok=True)
    source_dir = root / 'assets/flux-full/train256/train'
    local_images = out / 'images'
    local_images.mkdir(exist_ok=True)
    needed = sorted({(r['script_id'], r['character']) for r in rows})
    for script, character in needed:
        relative = standards[script, character]
        target = normalized / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            continue
        with Image.open(std_root / relative) as original:
            image = original.convert('L')
            pixels = np.asarray(image)
            border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
            assert float(border.mean()) < 128, f'STD polarity changed: {relative}'
            image = ImageOps.invert(image).resize((128, 128), Image.Resampling.BILINEAR)
            temporary = target.with_suffix('.tmp.png')
            image.save(temporary)
            os.replace(temporary, target)
    groups = {}
    prepared = []
    for i, row in enumerate(rows):
        works = json.loads(row['original_works']) if row['original_works'].strip() else []
        group = row['source'] + '|' + json.dumps(sorted(works), ensure_ascii=False)
        groups.setdefault(group, len(groups))
        image_target = local_images / row['relative_path']
        image_target.parent.mkdir(parents=True, exist_ok=True)
        if not image_target.exists():
            temporary_image = image_target.with_suffix('.tmp.png')
            shutil.copyfile(source_dir / row['relative_path'], temporary_image)
            os.replace(temporary_image, image_target)
        prepared.append(dict(row_id=i, image_path=str(image_target),
                             std_image_path=str(normalized / standards[row['script_id'], row['character']]),
                             writer_id=int(row['calligrapher_id']), script_id=int(row['script_id']),
                             character_id=int(row['character_id']), character=row['character'],
                             source_group=group, source_group_id=groups[group],
                             source=row['source'], work_id=group, img_id=row['img_id']))
    target = out / 'rows.csv'
    temporary = target.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(prepared[0]))
        writer.writeheader()
        writer.writerows(prepared)
    os.replace(temporary, target)
    result = dict(rows=len(rows), std_keys=len(needed), source_groups=len(groups),
                  missing_work_rows=sum(not r['original_works'].strip() for r in rows),
                  source_csv=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  output_csv=str(target), std_conversion='invert black-background STD, resize bilinear 128',
                  source_group='source + sorted original_works; missing work remains source-level group')
    (out / 'prepare.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root.resolve(), args.run_root.resolve())
