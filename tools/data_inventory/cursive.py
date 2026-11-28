"""Count all cursive authors from the source workbook without decoding images or OCR."""
from pathlib import Path
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import json
import os
import posixpath
import time
import xml.etree.ElementTree as ET
import zipfile

TOP8 = {'颜真卿','王羲之','欧阳询','宋徽宗','苏轼','黄庭坚','怀素','米芾'}


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def elements(stream):
    stack = []
    for event, elem in ET.iterparse(stream, events=('start','end')):
        if event == 'start':
            stack.append(elem)
        else:
            if elem.tag.rsplit('}',1)[-1] in ('row','si'):
                yield elem
                if len(stack)>1:
                    stack[-2].remove(elem)
                elem.clear()
            stack.pop()


def main():
    from opencc import OpenCC
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/root/Workspace/jdj'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    converter=OpenCC('t2s')

    @lru_cache(None)
    def author_name(name):
        name=converter.convert(name.strip())
        return '宋徽宗' if name=='赵佶' else name

    groups=defaultdict(lambda:dict(rows=0, paths=set(), chars=set(), works=set(), aliases=Counter()))
    paths=defaultdict(lambda:dict(authors=set(),chars=set()))
    save(args.output/'status.json',dict(state='running',phase='shared_strings'))
    with zipfile.ZipFile(args.root/'data.xlsx') as archive:
        with archive.open('xl/sharedStrings.xml') as stream:
            strings=[''.join(e.itertext()) for e in elements(stream)]
        rels={e.attrib['Id']:e.attrib['Target'] for e in ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))}
        sheets=[]
        for sheet in ET.fromstring(archive.read('xl/workbook.xml')).iter():
            if sheet.tag.rsplit('}',1)[-1]=='sheet' and '草' in sheet.attrib['name']:
                rid=next(v for k,v in sheet.attrib.items() if k.endswith('}id'))
                target=rels[rid]
                sheets.append(target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/'+target))
        assert sheets, 'No cursive sheet'
        for target in sheets:
            save(args.output/'status.json',dict(state='running',phase='parse_cursive'))
            with archive.open(target) as stream:
                for elem in elements(stream):
                    cells={}
                    for cell in elem:
                        col=''.join(c for c in cell.attrib.get('r','') if c.isalpha())
                        value=next((e.text or '' for e in cell if e.tag.endswith('}v')),'')
                        if cell.attrib.get('t')=='s' and value:value=strings[int(value)]
                        elif cell.attrib.get('t')=='inlineStr':value=''.join(cell.itertext())
                        cells[col]=value
                    if cells.get('B')=='author':continue
                    name=author_name(cells.get('B',''))
                    relative=cells.get('F','').strip()
                    if not name or not relative:continue
                    group=groups[name]
                    group['rows']+=1;group['paths'].add(relative)
                    group['chars'].add(cells.get('E',''));group['works'].add(cells.get('C',''))
                    group['aliases'][cells.get('B','')]+=1
                    paths[relative]['authors'].add(name);paths[relative]['chars'].add(cells.get('E',''))
    del strings
    save(args.output/'status.json',dict(state='running',phase='check_files',unique_paths=len(paths)))

    def exists(relative):
        path=args.root/relative.replace('zitie/','zitie_png/',1)
        if not path.is_file():path=Path(str(path).replace('/slices/','/'))
        return relative,str(path) if path.is_file() else ''

    present={}
    path_list=list(paths)
    with ThreadPoolExecutor(max_workers=12) as pool:
        for start_index in range(0,len(path_list),10000):
            present.update(pool.map(exists,path_list[start_index:start_index+10000]))
            save(args.output/'status.json',dict(state='running',phase='check_files',checked=len(present),total=len(paths)))
    result=[]
    for author,group in groups.items():
        files={present[p] for p in group['paths'] if present[p]}
        unambiguous={present[p] for p in group['paths'] if present[p] and len(paths[p]['authors'])==1}
        result.append(dict(author=author,in_top8=author in TOP8,annotation_rows=group['rows'],
            unique_metadata_paths=len(group['paths']),available_images=len(files),
            unambiguous_author_images=len(unambiguous),missing_paths=sum(not present[p] for p in group['paths']),
            labeled_characters=len(group['chars']),works=len(group['works']),
            raw_author_names=json.dumps(dict(group['aliases']),ensure_ascii=False)))
    result.sort(key=lambda r:-r['available_images'])
    with (args.output/'authors.csv').open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    report=dict(state='complete',source=str(args.root/'data.xlsx'),annotation_rows=sum(r['annotation_rows'] for r in result),
        unique_available_paths=len({p for p in present.values() if p}),authors=len(result),
        other_authors=[r for r in result if not r['in_top8']],top8_authors=[r for r in result if r['in_top8']],
        notes='dedup by resolved source image path; no pixel-hash dedup, OCR or image-quality certification; author aliases only t2s plus Zhao Ji',
        seconds=time.monotonic()-start)
    save(args.output/'summary.json',report)
    save(args.output/'status.json',dict(state='complete',seconds=report['seconds'],authors=len(result)))
    print(json.dumps(dict(authors=len(result),other_top20=report['other_authors'][:20],seconds=report['seconds']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
