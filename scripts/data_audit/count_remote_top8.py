"""Streaming XLSX audit; standard library only, suitable for nohup execution."""
import argparse
import json
import os
from pathlib import Path
import posixpath
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter

NAMES = ['颜真卿', '王羲之', '欧阳询', '宋徽宗', '苏轼', '黄庭坚', '怀素', '米芾']
ALIASES = dict({name: name for name in NAMES}, **{'赵佶': '宋徽宗'})


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def rows(stream):
    # Remove completed children from their parents, bounding XML tree memory.
    stack = []
    for event, elem in ET.iterparse(stream, events=('start', 'end')):
        if event == 'start':
            stack.append(elem)
            continue
        if elem.tag.rsplit('}', 1)[-1] in ('row', 'si'):
            yield elem
            if len(stack) > 1:
                stack[-2].remove(elem)
            elem.clear()
        stack.pop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/root/Workspace/jdj'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    status = {'state': 'running', 'pid': os.getpid(), 'phase': 'shared_strings'}
    save(args.output / 'status.json', status)
    totals, groups, headers = {}, {}, {}
    with zipfile.ZipFile(args.root / 'data.xlsx') as z:
        with z.open('xl/sharedStrings.xml') as stream:
            strings = [''.join(e.itertext()) for e in rows(stream)]
        print('shared strings:', len(strings), flush=True)
        rels = {e.attrib['Id']: e.attrib['Target'] for e in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        wb = ET.fromstring(z.read('xl/workbook.xml'))
        for sheet in wb.iter():
            if sheet.tag.rsplit('}', 1)[-1] != 'sheet':
                continue
            name = sheet.attrib['name']
            rid = next(v for k, v in sheet.attrib.items() if k.endswith('}id'))
            target = rels[rid]
            target = target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/' + target)
            status.update(phase=name)
            save(args.output / 'status.json', status)
            count = 0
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
                    if name not in headers:
                        headers[name] = cells
                        print('header:', name, cells, flush=True)
                        continue
                    count += 1
                    author = ALIASES.get(cells.get('B', '').strip())
                    if author:
                        group = groups.setdefault(author, {'rows': 0, 'sheets': Counter(), 'paths': set(), 'raw_authors': Counter()})
                        group['rows'] += 1
                        group['sheets'][name] += 1
                        group['raw_authors'][cells.get('B', '')] += 1
                        group['paths'].add(cells.get('F', '').strip())
            totals[name] = count
            print('completed:', name, count, flush=True)
    result = {'source': str(args.root / 'data.xlsx'), 'headers': headers, 'sheet_rows': totals, 'authors': {}}
    for author in NAMES:
        group = groups.get(author, {'rows': 0, 'sheets': {}, 'paths': set(), 'raw_authors': {}})
        paths = group.pop('paths')
        found_png, found_jpg, missing = set(), set(), []
        for path in paths:
            if not path:
                continue
            png = args.root / path.replace('zitie/', 'zitie_png/', 1)
            candidates = [png, Path(str(png).replace('/slices/', '/'))]
            hit = next((p for p in candidates if p.is_file()), None)
            if hit:
                found_png.add(str(hit))
            else:
                missing.append(path)
            jpg = args.root / 'zitie_jpg' / path
            if jpg.is_file():
                found_jpg.add(str(jpg))
        group.update(unique_metadata_paths=len(paths), png_files=len(found_png), jpg_files=len(found_jpg), missing_png=len(missing), missing_examples=missing[:5])
        result['authors'][author] = group
    result['elapsed_seconds'] = round(time.time() - started, 2)
    save(args.output / 'result.json', result)
    save(args.output / 'status.json', {'state': 'complete', 'elapsed_seconds': result['elapsed_seconds']})
    print('complete', result['elapsed_seconds'], flush=True)


if __name__ == '__main__':
    main()
