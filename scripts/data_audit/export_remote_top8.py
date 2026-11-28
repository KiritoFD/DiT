"""Copy Top8 PNGs and write one CSV row per (author, source image)."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import posixpath
import random
import shutil
import time
import xml.etree.ElementTree as ET
import zipfile

from count_remote_top8 import ALIASES, NAMES, rows, save


def export(root, output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'images.csv').exists():
        raise FileExistsError('Completed export already exists')
    started = time.time()
    status = {'state': 'running', 'phase': 'parse'}
    save(output / 'status.json', status)
    images = {}
    missing = Counter()
    matched = Counter()
    with zipfile.ZipFile(root / 'data.xlsx') as z:
        with z.open('xl/sharedStrings.xml') as stream:
            strings = [''.join(e.itertext()) for e in rows(stream)]
        rels = {e.attrib['Id']: e.attrib['Target'] for e in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        for sheet in ET.fromstring(z.read('xl/workbook.xml')).iter():
            if not sheet.tag.endswith('}sheet'):
                continue
            name = sheet.attrib['name']
            rid = next(v for k, v in sheet.attrib.items() if k.endswith('}id'))
            target = rels[rid]
            target = target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/' + target)
            save(output / 'status.json', dict(status, sheet=name))
            with z.open(target) as stream:
                for row in rows(stream):
                    cells = {}
                    for cell in row:
                        col = ''.join(c for c in cell.attrib.get('r', '') if c.isalpha())
                        value = next((e.text or '' for e in cell if e.tag.endswith('}v')), '')
                        if cell.attrib.get('t') == 's' and value:
                            value = strings[int(value)]
                        elif cell.attrib.get('t') == 'inlineStr':
                            value = ''.join(cell.itertext())
                        cells[col] = value
                    author = ALIASES.get(cells.get('B', '').strip())
                    if not author:
                        continue
                    matched[author] += 1
                    source = root / cells['F'].strip().replace('zitie/', 'zitie_png/', 1)
                    if not source.is_file():
                        source = Path(str(source).replace('/slices/', '/'))
                    if not source.is_file():
                        missing[author] += 1
                        continue
                    key = (author, str(source))
                    if key not in images:
                        digest = hashlib.sha256(str(source).encode()).hexdigest()
                        relative = Path('images') / author / digest[:2] / (digest + '.png')
                        images[key] = {'author': author, 'relative_path': str(relative),
                                       'path': str(output / relative), 'source_path': str(source),
                                       'char': set(), 'script': set(), 'works': set(), 'record_count': 0}
                    item = images[key]
                    for field, col in [('char', 'E'), ('script', 'D'), ('works', 'C')]:
                        item[field].add(cells.get(col, ''))
                    item['record_count'] += 1
            print('parsed', name, 'unique images', len(images), flush=True)
    del strings
    status['phase'] = 'copy'
    save(output / 'status.json', dict(status, total=len(images)))

    def copy(item):
        dest = Path(item['path'])
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if dest.stat().st_size == Path(item['source_path']).stat().st_size:
                return dest.stat().st_size
            dest.unlink()
        os.link(item['source_path'], dest)
        size = dest.stat().st_size
        if size != Path(item['source_path']).stat().st_size:
            raise RuntimeError('Copy size mismatch: ' + str(dest))
        return size

    total_bytes = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for count, size in enumerate(pool.map(copy, images.values()), 1):
            total_bytes += size
            if count % 10000 == 0:
                save(output / 'status.json', dict(status, copied=count, total=len(images)))
                print('copied', count, flush=True)
    fields = ['author', 'char', 'script', 'works', 'relative_path', 'path', 'source_path', 'record_count']
    csv_tmp = output / 'images.csv.tmp'
    with csv_tmp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in images.values():
            writer.writerow(dict(item, **{k: json.dumps(sorted(item[k]), ensure_ascii=False) for k in ['char', 'script', 'works']}))
    csv_tmp.replace(output / 'images.csv')
    rng = random.Random(20261127)
    samples = []
    counts = Counter()
    for name in NAMES:
        candidates = [item for item in images.values() if item['author'] == name]
        counts[name] = len(candidates)
        for index, item in enumerate(rng.sample(candidates, min(6, len(candidates)))):
            sample = output / 'samples' / name / ('%02d.png' % index)
            sample.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item['path'], sample)
            samples.append(dict(author=name, char=sorted(item['char']), script=sorted(item['script']), path=item['path'], sample_path=str(sample)))
    save(output / 'samples.json', samples)
    summary = dict(state='complete', images=len(images), by_author=counts, matched_rows=matched,
                   missing_image_rows=missing, bytes=total_bytes, elapsed_seconds=round(time.time() - started, 2),
                   csv=str(output / 'images.csv'), dedup='author + source path; no content dedup',
                   storage='hardlinks; completed copies from initial pass retained; pixel edits may affect source',
                   metadata='char/script/works are JSON arrays, retaining all labels for duplicate records')
    save(output / 'summary.json', summary)
    save(output / 'status.json', summary)
    print('complete', summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/root/Workspace/jdj'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        export(args.root, args.output)
    except Exception as exc:
        if args.output.is_dir():
            save(args.output / 'status.json', {'state': 'failed', 'error': repr(exc)})
        raise
