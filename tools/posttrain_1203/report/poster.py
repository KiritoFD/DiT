"""Render existing evaluation PNGs; never run a model or alter stroke geometry."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

SLOTS = (('怀素', '草'), ('苏轼', '行'), ('黄庭坚', '行'),
         ('宋徽宗', '楷'), ('王羲之', '行'), ('颜真卿', '楷'),
         ('米芾', '行'), ('欧阳询', '楷'), ('王羲之', '楷'))
FONT = Path(__file__).resolve().parents[2] / 'fonts/SimHei.ttf'


def rows_from(path):
    if path.suffix == '.json':
        rows = json.loads(path.read_text(encoding='utf-8'))['samples']
    else:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
    result = {}
    for row in rows:
        item = dict(img_id=int(row['img_id']),
                    idx=int(row['idx'] if 'idx' in row else row['index']),
                    character=row['char'] if 'char' in row else row['character'],
                    calligrapher=row['calligrapher'], script=row['script'])
        if item['img_id'] in result:
            raise ValueError(f'Duplicate image ID in {path}: {item["img_id"]}')
        result[item['img_id']] = item
    if len({row['idx'] for row in result.values()}) != len(result):
        raise ValueError(f'Duplicate image index in {path}')
    return result


def identity(row):
    return row['img_id'], row['character'], row['calligrapher'], row['script']


def evaluation(path, label, step):
    root = path.resolve()
    complete = json.loads((root / 'complete.json').read_text(encoding='utf-8'))
    protocol = complete['identity']
    if (protocol['step'], protocol['device'], protocol['ema'], protocol['sampler'],
            protocol['steps'], protocol['cfg']) != (step, '3090_gpu', True, 'heun', 50, 1.):
        raise ValueError(f'Unexpected GPU evaluation protocol: {root}')
    manifest = root / 'eval_stdskel_batch.csv'
    rows = rows_from(manifest)
    if len(rows) != 200 or {row['idx'] for row in rows.values()} != set(range(200)):
        raise ValueError(f'Expected a complete unique eval200 panel: {manifest}')
    images = root / 'eval_samples_ctrl' / f'step{step:07d}' / 'eval200fix'
    return dict(label=label, directory=images, manifest=manifest, pattern='g{idx}.png',
                rows=rows, protocol=protocol, historical=False)


def select_panel(rows):
    chosen = [rows[204638], rows[404903]]
    for row, index, char in zip(chosen, (19, 191), ('乘', '冠')):
        if (row['idx'], row['character'], row['calligrapher'], row['script']) != (index, char, '欧阳询', '楷'):
            raise ValueError(f'Hard-case identity differs from the fixed eval200: {row}')
    ordered = sorted(rows.values(), key=lambda row: row['idx'])
    used = {row['character'] for row in chosen}
    available = { (row['calligrapher'], row['script']) for row in ordered }
    for slot in (slot for slot in SLOTS if slot in available):
        count = sum((row['calligrapher'], row['script']) == slot for row in chosen)
        for row in ordered:
            if count == 2:
                break
            if (row['calligrapher'], row['script']) == slot and row['character'] not in used:
                chosen.append(row); used.add(row['character']); count += 1
        if count != 2:
            raise ValueError(f'Cannot choose two distinct characters for training slot {slot}')
    while len(chosen) < 20:
        counts = Counter((row['calligrapher'], row['script']) for row in chosen)
        candidates = [row for row in ordered if row['character'] not in used
                      and (row['calligrapher'], row['script']) in SLOTS]
        row = min(candidates, key=lambda row: (counts[row['calligrapher'], row['script']], row['idx']))
        chosen.append(row); used.add(row['character'])
    return sorted(chosen, key=lambda row: (SLOTS.index((row['calligrapher'], row['script'])), row['idx']))


def historical_columns(config):
    if config is None:
        return []
    columns = json.loads(config.read_text(encoding='utf-8'))
    result = []
    for column in columns:
        configured_dir = Path(column['directory'])
        if not configured_dir.is_absolute():
            configured_dir = config.parent / configured_dir
        directory_path = configured_dir.resolve()
        manifest_path = (config.parent / column['manifest']).resolve()
        if not directory_path.is_dir() or not manifest_path.is_file():
            continue
        directory = directory_path
        manifest = manifest_path
        label = column['label']
        historical_status = ('historical descriptive comparison; protocol may differ; '
                             'checkpoint step not established')
        result.append(dict(label=label, directory=directory, manifest=manifest,
                           pattern=column['pattern'], rows=rows_from(manifest),
                           historical=True, protocol={'status': historical_status},
                           step=None, image_pattern=column['pattern']))
    return result


def image_path(column, row, pattern=None):
    if column.get('image_pattern'):
        if row['img_id'] not in column['rows']:
            return None
        record = column['rows'][row['img_id']]
        if identity(record) != identity(row):
            raise ValueError(f'Label mismatch for {row["img_id"]} in {column["manifest"]}')
        name = column['image_pattern'].format(**record)
        path = column['image_sources'][name] if column.get('image_sources') else column['directory'] / name
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    if column['historical'] and row['img_id'] not in column['rows']:
        return None
    record = column['rows'][row['img_id']]
    if identity(record) != identity(row):
        raise ValueError(f'Label mismatch for {row["img_id"]} in {column["manifest"]}')
    return column['directory'] / (column['pattern'] if pattern is None else pattern).format(**record)


def evolution_history(manifest_path, archive_root, step):
    manifest_path = manifest_path.resolve()
    root = (archive_root / 'sources').resolve()
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    rows = {int(row['img_id']): dict(img_id=int(row['img_id']), idx=int(row['index']),
            character=row['character'], calligrapher=row['calligrapher'], script=row['script'])
            for row in manifest['samples']}
    entries = {item['name']: item for item in manifest['files']}
    pattern = f'{step}_{{idx}}.png'
    rows = {iid: row for iid, row in rows.items()
            if pattern.format(idx=row['idx']) in entries}
    sources = {name: Path(item['source']) for name, item in entries.items()}
    return dict(label=f'V4 {step // 1000}k', directory=root, manifest=manifest_path,
                pattern=pattern, rows=rows, historical=True, image_pattern=pattern,
                image_sources=sources, step=step,
                protocol={'status': 'historical V4 evolution poster manifest; descriptive only'})


def load_image(path):
    with Image.open(path) as source:
        if source.size != (256, 256):
            raise ValueError(f'Expected an unmodified 256px source PNG: {path}, {source.size}')
        return source.convert('RGB')


def render(parent, control, treatment, history, output, font_path, cell=224, synthetic=False):
    reference = parent['rows']
    for column in (control, treatment):
        for key in ('source_csv_sha256', 'noise', 'sampler', 'steps', 'cfg', 'eval_batch'):
            if column['protocol'][key] != parent['protocol'][key]:
                raise ValueError(f'Matched protocol field {key} differs: {column["label"]}')
        if set(column['rows']) != set(reference):
            raise ValueError(f'Evaluation image IDs differ: {column["label"]}')
        for image_id, row in reference.items():
            if identity(column['rows'][image_id]) != identity(row):
                raise ValueError(f'Evaluation labels differ at image {image_id}')
    rows = select_panel(reference)
    present = {(row['calligrapher'], row['script']) for row in rows}
    missing = [list(slot) for slot in SLOTS if slot not in present]
    generated = history + [parent, control, treatment]
    labels = ['GT'] + [column['label'] for column in generated]
    if len(set(labels)) != len(labels):
        raise ValueError('Column labels must be unique')
    sources = []
    tiles = []
    for row in rows:
        gt_path = image_path(parent, row, 'gt{idx}.png')
        gt = load_image(gt_path)
        for column in (control, treatment):
            if ImageChops.difference(gt, load_image(image_path(column, row, 'gt{idx}.png'))).getbbox():
                raise ValueError(f'GT pixels disagree at image {row["img_id"]}: {column["label"]}')
        paths = [gt_path] + [image_path(column, row) for column in generated]
        unavailable = {column['label']: dict(reason='img_id absent from explicitly supplied historical manifest',
                                              img_id=row['img_id'], manifest=str(column['manifest']),
                                              step=column.get('step'))
                       for column, path in zip(generated, paths[1:]) if path is None}
        tiles.append([load_image(path) if path is not None else None for path in paths])
        sources.append(dict(**row, images={label: str(path) if path is not None else None
                                          for label, path in zip(labels, paths)},
                            unavailable_sources=unavailable))
    margin, label_width, gap = 30, 190, 12
    banner = 78 if synthetic else 0
    header, row_height, footer = 160 + banner, cell + 20, 74
    width = margin * 2 + label_width + len(labels) * (cell + gap) - gap
    height = header + len(rows) * row_height + footer
    canvas = Image.new('RGB', (width, height), '#f3f5f8')
    draw = ImageDraw.Draw(canvas)
    title_font, body_font = ImageFont.truetype(str(font_path), 30), ImageFont.truetype(str(font_path), 21)
    small_font = ImageFont.truetype(str(font_path), 16)
    if synthetic:
        draw.rectangle((0, 0, width, banner), fill='#ffe4e4')
        draw.text((margin, 15), 'SYNTHETIC / LAYOUT TEST',
                  font=ImageFont.truetype(str(font_path), 42), fill='#b00020')
    draw.text((margin, 24 + banner), 'S4 · matched post-training · fixed 20-character panel',
              font=title_font, fill='#152238')
    draw.text((margin, 70 + banner),
              f'{len(present)}/9 training slots | includes 乘 / 冠 | reused diagnostic panel',
              font=body_font, fill='#536175')
    if missing:
        absent = ' / '.join(f'{writer}·{script}' for writer, script in missing)
        draw.text((margin, 95 + banner), f'Missing from eval200: {absent}', font=small_font, fill='#a04236')
    for index, label in enumerate(labels):
        x = margin + label_width + index * (cell + gap)
        if draw.textlength(label, font=body_font) > cell:
            raise ValueError(f'Column label is too long: {label}')
        label_x = x + (cell - draw.textlength(label, font=body_font)) / 2
        draw.text((label_x, 116 + banner), label, font=body_font, fill='#152238')
    for number, (row, images) in enumerate(zip(rows, tiles)):
        y = header + number * row_height
        draw.text((margin, y + 24), row['calligrapher'], font=title_font, fill='#152238')
        draw.text((margin, y + 72), f'{row["script"]}书 · {row["character"]}', font=title_font, fill='#34445b')
        draw.text((margin, y + 122), f'img {row["img_id"]}', font=small_font, fill='#65748b')
        draw.text((margin, y + 150), f'eval idx {row["idx"]}', font=small_font, fill='#65748b')
        for index, tile in enumerate(images):
            x = margin + label_width + index * (cell + gap)
            if tile is None:
                draw.rectangle((x, y, x + cell, y + cell), fill='#fff4ec')
                text = '未存档'
                draw.text((x + (cell - draw.textlength(text, font=title_font)) / 2, y + 76),
                          text, font=title_font, fill='#9d4933')
                draw.text((x + 20, y + 124), 'Not in history manifest', font=small_font, fill='#9d4933')
            else:
                canvas.paste(tile.resize((cell, cell), Image.Resampling.LANCZOS), (x, y))
            draw.rectangle((x, y, x + cell, y + cell), outline='#ccd3df')
    disclaimer = ('Display resize only; no crop, alignment, thresholding or stroke correction. '
                  'Historical columns are descriptive.')
    draw.text((margin, height - 55), disclaimer, font=small_font, fill='#536175')
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    fields = ['img_id', 'idx', 'character', 'calligrapher', 'script'] + labels
    fields.extend(f'{column["label"]} unavailable reason' for column in history)
    with output.with_suffix('.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        writer.writerows({**{key: row[key] for key in fields[:5]}, **row['images'],
                          **{f'{label} unavailable reason': value['reason']
                             for label, value in row['unavailable_sources'].items()}} for row in sources)
    selection = ('fixed hard cases, two distinct characters per available training slot, '
                 'then lowest-index balanced additions; no metric selection')
    provenance = dict(selection=selection, n=20,
                      expected_slots=[list(slot) for slot in SLOTS],
                      present_slots=[list(slot) for slot in SLOTS if slot in present],
                      missing_slots=missing, history_provided=bool(history),
                      synthetic_layout_test=synthetic,
                      columns=[dict(label=column['label'], manifest=str(column['manifest']),
                                    protocol=column['protocol']) for column in generated],
                      samples=sources, output_size=[width, height])
    output.with_suffix('.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'control', 'treatment', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--history-config', type=Path)
    parser.add_argument('--treatment-label', default='foreground 103k')
    parser.add_argument('--v4-evolution', type=Path,
                        help='Existing v4_evolution_poster manifest.json; uses stored 10k/20k/30k/40k PNGs')
    parser.add_argument('--v4-step', type=int, choices=(10000, 20000, 30000, 40000), default=40000)
    parser.add_argument('--font', type=Path, default=FONT)
    parser.add_argument('--synthetic', action='store_true',
                        help='Prominently mark synthetic layout fixtures; never use for model results')
    args = parser.parse_args()
    history = historical_columns(args.history_config)
    if args.v4_evolution:
        history.append(evolution_history(args.v4_evolution, args.v4_evolution.parent, args.v4_step))
    result = render(evaluation(args.parent, '100k', 100000),
                    evaluation(args.control, 'control 103k', 103000),
                    evaluation(args.treatment, args.treatment_label, 103000),
                    history, args.out, args.font, synthetic=args.synthetic)
    print(json.dumps(dict(output=str(args.out), n=result['n'], size=result['output_size'])))


if __name__ == '__main__':
    main()
