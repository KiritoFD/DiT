"""Fixed 36-pair CPU source-chain review; never modifies images or training CSV."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def select(rows):
    slots = defaultdict(list)
    for row in rows:
        slots[(row['calligrapher'], row['script'])].append(row)
    selected, used, gaps = [], set(), []
    inverted_candidates = [row for row in rows if row['is_inverted'] == '1']

    def take(candidates, count, reason):
        added = 0
        for row in candidates:
            if row['img_id'] in used:
                continue
            selected.append((row, reason))
            used.add(row['img_id'])
            added += 1
            if added == count:
                break
        if added < count:
            gaps.append(dict(category=reason, requested=count, found=added))

    for (writer, script), group in sorted(slots.items()):
        available = sorted({row['dataset_group'] for row in group})
        if {'flux', 'new'} <= set(available):
            for source in ('flux', 'new'):
                take((r for r in group if r['dataset_group'] == source), 1,
                     f'slot:{writer}/{script};cohort:{source}')
        else:
            take(group, 2, f'slot:{writer}/{script};available_cohorts:{available}')
    for character in ('乘', '冠'):
        take((r for r in rows if (r['calligrapher'], r['script'], r['character']) ==
              ('欧阳询', '楷', character)), 3, f'hard_condition:{character};different_image_from_eval')
    take(inverted_candidates, 4, 'historical_inverted_flag;needs_visual_check')
    categories = [
        ('review_flag', lambda r: bool(r['review_flags'].strip())),
        ('rejection_metadata', lambda r: bool(r['reject_reasons'].strip())),
        ('author_reassignment', lambda r: bool(r['original_author']) and
         r['original_author'] != r['calligrapher']),
        ('works_missing', lambda r: not r['original_works'].strip()),
        ('works_present', lambda r: bool(r['original_works'].strip())),
    ]
    for label, predicate in categories:
        take((r for r in rows if predicate(r)), 1, label)
    take(sorted(rows, key=lambda r: float(r['ink_ratio'])), 2, 'lowest_stored_ink_metadata')
    take(sorted(rows, key=lambda r: -float(r['ink_ratio'])), 2, 'highest_stored_ink_metadata')
    take(sorted(rows, key=lambda r: -float(r['max_stroke_width'])), 1, 'largest_stored_width_metadata')
    if len(selected) < 36:
        take(rows, 36-len(selected), 'fixed_csv_order_fill_unavailable_strata')
    if len(selected) != 36:
        raise ValueError(f'Expected36 unique audit rows, got{len(selected)}')
    return selected, gaps


def image_info(path):
    if not path.is_file():
        return dict(path=str(path), exists=False)
    with Image.open(path) as image:
        rgb = np.asarray(image.convert('RGB'))
        original_size = image.size
        small = np.asarray(image.convert('RGB').resize((256, 256), Image.Resampling.BICUBIC))
    gray = small.astype(np.float32).mean(axis=2)/255
    edge = np.zeros((256, 256), bool)
    edge[:12] = edge[-12:] = True
    edge[:, :12] = edge[:, -12:] = True
    return dict(path=str(path), exists=True, size=list(original_size),
                mean_gray=float(gray.mean()), border_median=float(np.median(gray[edge])),
                dark_fraction=float((gray < .5).mean()),
                border_dark_fraction=float((gray[edge] < .5).mean()),
                unique_u8_levels=len(np.unique(rgb)))


def image_change(before, after):
    if not before['exists'] or not after['exists']:
        return dict(available=False)
    left, right = [], []
    for info, output in ((before, left), (after, right)):
        with Image.open(info['path']) as image:
            output.extend(np.asarray(image.convert('RGB').resize(
                (256, 256), Image.Resampling.BICUBIC), dtype=np.float32)/255.)
    a, b = np.stack(left), np.stack(right)
    return dict(available=True, pixel_identical=bool(np.array_equal(a, b)),
                mean_abs_rgb_change=float(np.abs(a-b).mean()),
                dark_fraction_change=float((b.mean(axis=2) < .5).mean() -
                                           (a.mean(axis=2) < .5).mean()))


def render(records, output, font):
    labels = [('raw_by_id', 'Earlier selection by same img_id'),
              ('source_image_path', 'CSV previous/source input'),
              ('selected_source', 'Selected V4/Klein candidate'),
              ('image_path', 'Final train256 target')]
    title = ImageFont.truetype(str(font), 20)
    body = ImageFont.truetype(str(font), 15)
    width, height, row_height = 1180, 110+9*230, 230
    outputs = []
    for page in range(4):
        image = Image.new('RGB', (width, height), '#f2f4f7')
        draw = ImageDraw.Draw(image)
        draw.text((12, 12), f'Fixed source-chain audit {page+1}/4 — CPU; no correction/deletion',
                  font=title, fill='#172538')
        for col, (_, label) in enumerate(labels):
            draw.text((260+col*225, 63), label, font=body, fill='#24364b')
        for position, record in enumerate(records[page*9:(page+1)*9]):
            y = 95+position*row_height
            draw.text((12, y+15), f'{record["writer"]} · {record["script"]} · {record["char"]}',
                      font=title, fill='#172538')
            draw.text((12, y+48), f'img{record["img_id"]}', font=body, fill='#3d4f60')
            draw.text((12, y+73), record['dataset_group']+' / '+record['source'],
                      font=body, fill='#3d4f60')
            reason = record['selection_reason']
            for line in range(4):
                draw.text((12, y+102+line*18), reason[line*23:(line+1)*23],
                          font=body, fill='#3d4f60')
            for col, (key, _) in enumerate(labels):
                x = 260+col*225
                info = record['images'][key]
                if info['exists']:
                    with Image.open(info['path']) as source:
                        tile = source.convert('RGB').resize((200, 200), Image.Resampling.LANCZOS)
                    image.paste(tile, (x, y))
                    draw.text((x, y+203), f'dark={info["dark_fraction"]:.3f} edge={info["border_median"]:.2f}',
                              font=body, fill='#3d4f60')
                else:
                    draw.rectangle((x, y, x+200, y+200), fill='#fff1e8')
                    draw.text((x+20, y+76), 'NOT AVAILABLE', font=body, fill='#a14a32')
        path = output/f'source_review_{page+1:02d}.png'
        image.save(path)
        outputs.append(str(path))
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-csv', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--font', type=Path, required=True)
    args = parser.parse_args()
    rows = read_csv(args.train_csv)
    selected, gaps = select(rows)
    records = []
    for row, reason in selected:
        identity = (row['calligrapher'], row['script'], row['character'])
        target = Path(row['image_path'])
        if (target.parent.parent.parent.name, target.parent.parent.name, target.parent.name) != identity:
            raise ValueError(f'Target path/labels disagree: {target} vs {identity}')
        paths = {key: Path(row[key]) for key in ('source_image_path', 'selected_source', 'image_path')}
        paths['raw_by_id'] = args.project_root/'data/selection_8writers/imgs'/f'{row["img_id"]}.png'
        paths = {key: path if path.is_absolute() else args.project_root/path for key, path in paths.items()}
        images = {key: image_info(path) for key, path in paths.items()}
        records.append(dict(img_id=int(row['img_id']), writer=row['calligrapher'], script=row['script'],
                            char=row['character'], dataset_group=row['dataset_group'], source=row['source'],
                            selection_reason=reason, historical_is_inverted=row['is_inverted'],
                            original_author=row['original_author'], original_works=row['original_works'],
                            processing=row['processing'], disposition=row['disposition'],
                            review_flags=row['review_flags'], images=images,
                            adjacent_changes=dict(
                                raw_to_source=image_change(images['raw_by_id'], images['source_image_path']),
                                source_to_selected=image_change(images['source_image_path'], images['selected_source']),
                                selected_to_final=image_change(images['selected_source'], images['image_path']))))
    args.out.mkdir(parents=True, exist_ok=True)
    pages = render(records, args.out, args.font)
    report = dict(n=len(records), selection='9slotsx2 + hard cells2x3 + metadata strata to36; no eval metric selection',
                  selection_seed=None, selected_source_hashing=False,
                  missing_strata=gaps, train_rows=len(rows),
                  historical_flag_counts=dict(Counter(row['is_inverted'] for row in rows)),
                  selected_slots=dict(Counter(r['writer']+'/'+r['script'] for r in records)),
                  samples=records, pages=pages, source_image_hashing=False,
                  boundary='Previous/source paths may already be binary/cleaned, not earliest raw scans; same-condition training rows are different images from eval targets. No asset modified.')
    (args.out/'source_review.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(n=len(records), missing_strata=gaps, pages=pages), ensure_ascii=False))


if __name__ == '__main__':
    main()
