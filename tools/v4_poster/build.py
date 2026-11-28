"""Export deterministic cross-writer samples and render one evolution poster."""
import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path

STEPS = [10000, 20000, 30000, 40000]
SLOTS = [('怀素', '草', 2), ('欧阳询', '楷', 3), ('王羲之', '楷', 3),
         ('米芾', '行', 2), ('苏轼', '行', 3), ('宋徽宗', '楷', 2),
         ('颜真卿', '楷', 3), ('黄庭坚', '行', 2)]


def export(destination):
    root = Path('/root/Workspace/DiT/assets/top8_merged_v4_20261127/cpu_eval')
    rows = list(csv.DictReader((root / '0040000/validation.csv').open(encoding='utf-8-sig')))
    selected, used = [], set()
    for writer, script, count in SLOTS:
        candidates = [i for i, r in enumerate(rows)
                      if r['calligrapher'] == writer and r['script'] == script]
        for j in range(count):
            center = (len(candidates) - 1) * j / (count - 1)
            order = sorted(range(len(candidates)), key=lambda k: (abs(k-center), k))
            index = next(candidates[k] for k in order if rows[candidates[k]]['character'] not in used)
            used.add(rows[index]['character'])
            selected.append(dict(index=index, **rows[index]))
    assert len(selected) == len(used) == 20
    assert len({r['calligrapher'] for r in selected}) == 8
    destination.mkdir(parents=True, exist_ok=True)
    manifest = dict(steps=STEPS, selection='evenly spaced within each allowed writer/script; unique characters; no metric-based selection',
                    samples=selected, source_root=str(root), protocols={}, files=[])
    archive = destination / 'source_images.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for step in STEPS:
            folder = root / f'{step:07d}'
            assert (folder / 'complete.json').is_file()
            step_rows = list(csv.DictReader((folder / 'validation.csv').open(encoding='utf-8-sig')))
            sample_root = folder / 'eval_samples_ctrl' / f'step{step:07d}' / 'eval200fix'
            manifest['protocols'][str(step)] = json.loads((sample_root / 'protocol.json').read_text())
            index_rows = [json.loads(s) for s in (sample_root / 'png_index.jsonl').read_text().splitlines()]
            by_index = {int(r['index']): r for r in index_rows}
            for row in selected:
                i = row['index']
                assert step_rows[i]['img_id'] == row['img_id']
                assert step_rows[i]['character'] == row['character']
                record = by_index[i]
                assert str(record['sample_id']) == row['img_id']
                if step == STEPS[0]:
                    row['std_tensor_sha256'] = record['std_tensor_sha256']
                else:
                    assert row['std_tensor_sha256'] == record['std_tensor_sha256']
                files = [(sample_root / f'g{i}.png', f'{step}_{i}.png')]
                if step == STEPS[-1]:
                    files += [(sample_root / f'gt{i}.png', f'gt_{i}.png'),
                              (folder / 'eval_samples_ctrl/eval200fix_input_g' / f'g{i}.png', f'input_{i}.png')]
                for path, name in files:
                    assert path.is_file(), path
                    tar.add(path, arcname=name)
                    manifest['files'].append(dict(name=name, source=str(path),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        text = json.dumps(manifest, ensure_ascii=False, indent=2)
        (destination / 'manifest.json').write_text(text, encoding='utf-8')
    print(json.dumps(dict(samples=len(selected), writers=8, files=len(manifest['files']),
                         archive=str(archive), protocols=manifest['protocols']), ensure_ascii=False))


def render(destination):
    from PIL import Image, ImageDraw, ImageFont
    manifest = json.loads((destination / 'manifest.json').read_text(encoding='utf-8'))
    files = destination / 'sources'
    files.mkdir(exist_ok=True)
    with tarfile.open(destination / 'source_images.tar.gz') as archive:
        archive.extractall(files, filter='data')
    for item in manifest['files']:
        assert hashlib.sha256((files/item['name']).read_bytes()).hexdigest() == item['sha256']
    font_path = 'C:/Windows/Fonts/msyh.ttc'
    font = lambda n: ImageFont.truetype(font_path, n)
    cell, gap, label, margin = 224, 12, 195, 38
    header, row_height = 228, 244
    width = margin * 2 + label + 6 * cell + 5 * gap
    height = header + len(manifest['samples']) * row_height + 95
    image = Image.new('RGB', (width, height), '#f3f5f8')
    draw = ImageDraw.Draw(image)
    draw.text((margin, 27), 'V4 训练演进 · 固定 20 字', font=font(47), fill='#152238')
    draw.text((margin, 98), '8 位书法家  |  10k → 20k → 30k → 40k  |  同一样本、同一输入条件',
              font=font(25), fill='#536175')
    draw.text((margin, 140), '按各组样本位置均匀选取，每家 2–3 字；仅复用已有评测图片，未按效果筛选。',
              font=font(23), fill='#536175')
    columns = [('输入', 'input'), ('10k', '10000'), ('20k', '20000'),
               ('30k', '30000'), ('40k', '40000'), ('GT', 'gt')]
    for col, (title, _) in enumerate(columns):
        x = margin + label + col * (cell + gap)
        draw.text((x + (cell-draw.textlength(title, font=font(29)))/2, 184), title,
                  font=font(29), fill='#152238')
    for number, row in enumerate(manifest['samples']):
        y = header + number * row_height
        writer, script, char, ident = row['calligrapher'], row['script'], row['character'], row['img_id']
        draw.text((margin, y + 26), writer, font=font(32), fill='#152238')
        draw.text((margin, y + 80), f'{script}书 · {char}', font=font(29), fill='#34445b')
        draw.text((margin, y + 132), f'#{ident}', font=font(20), fill='#65748b')
        for col, (_, prefix) in enumerate(columns):
            x = margin + label + col * (cell + gap)
            path = files / f'{prefix}_{row["index"]}.png'
            with Image.open(path) as sample:
                tile = sample.convert('RGB').resize((cell, cell), Image.Resampling.LANCZOS)
            image.paste(tile, (x, y))
            draw.rectangle((x, y, x+cell, y+cell), outline='#ccd3df', width=1)
        if number < len(manifest['samples'])-1 and writer != manifest['samples'][number+1]['calligrapher']:
            draw.line((margin, y+row_height-10, width-margin, y+row_height-10), fill='#aab7c9', width=2)
    draw.text((margin, height-64), 'V4 原数据阶段（切换清洗 V5 之前）  ·  所有预测来自完整评测；GT 为评测保存的真值图。',
              font=font(23), fill='#536175')
    output = destination / 'v4_evolution_10k_20k_30k_40k_20chars.png'
    image.save(output)
    print(output.resolve(), image.size)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('export', 'render'))
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    (export if args.mode == 'export' else render)(args.destination)
