#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a staged selection from UNIFIED_RAW (cleaned 393,486 PNGs).

Selection = user's strict (writer, script) pairs
          + ALL 草书 rows for those writers (extra cursive, user emphasised cursive).
Writes a manifest CSV next to the images. No data leaves 4090 here.
"""
import csv, json, os, collections

ROOT = '/root/Workspace/xy/UNIFIED_RAW'
OUT = '/root/Workspace/xy/_selection_8writers_20261115'
CSV = os.path.join(ROOT, 'meta/train_clean.csv')

WRITERS = ['颜真卿', '王羲之', '欧阳询', '宋徽宗', '苏轼', '黄庭坚', '怀素', '米芾']
ALIAS = {'赵佶': '宋徽宗', '宋徽宗': '宋徽宗'}   # repo convention: 赵佶 -> 宋徽宗
# user's table, expanded to (writer, script)
STRICT = {
    ('颜真卿', '楷'), ('王羲之', '楷'), ('欧阳询', '楷'), ('宋徽宗', '楷'),
    ('苏轼', '行'), ('黄庭坚', '行'), ('黄庭坚', '草'), ('怀素', '草'),
    ('米芾', '行'),
}
# 宋徽宗(赵佶) appears under BOTH names in raw data; both count for 楷.
STRICT |= {('赵佶', '楷')}

os.makedirs(OUT, exist_ok=True)
rows = []
bypair = collections.Counter()
src = collections.Counter()
missing = 0
total = 0

with open(CSV, encoding='utf-8') as f:
    for r in csv.DictReader(f):
        w0, s = r['calligrapher'], r['script']
        w = ALIAS.get(w0, w0)
        if w not in WRITERS:
            continue
        bypair[(w, s)] += 1
        is_strict = (w, s) in STRICT
        is_cursive = (s == '草')
        if not (is_strict or is_cursive):
            continue
        ip = r['image_path']
        fp = ip if os.path.isabs(ip) else os.path.join(ROOT, ip)
        if not os.path.isfile(fp):
            missing += 1
            continue
        sz = os.path.getsize(fp)
        total += sz
        tag = 'strict' if is_strict else 'extra_cursive'
        src[(r['source'], tag)] += 1
        rows.append(dict(
            img_id=r['img_id'], image_path=ip, calligrapher_raw=w0,
            calligrapher=w, script=s, character=r['character'],
            source=r['source'], tag=tag, slot_name=r['slot_name'],
            pair_id=r['pair_id'], max_stroke_width=r['max_stroke_width'],
            is_inverted=r['is_inverted'], ink_ratio=r['ink_ratio'],
        ))

# manifest (UTF-8 BOM for Excel) + selection filter description
man = os.path.join(OUT, 'manifest.csv')
with open(man, 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)

summary = dict(
    strict_pairs=sorted([list(x) for x in STRICT]),
    extra_rule='ALL script=草 rows for the 8 writers, in addition to strict pairs',
    alias=ALIAS, n_rows=len(rows), n_bytes=total,
    by_pair={f'{a}/{b}': n for (a, b), n in sorted(bypair.items())},
    by_source_tag={f'{a}/{b}': n for (a, b), n in sorted(src.items())},
    missing=missing,
)
with open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)

# file list for tar --files-from (relative to ROOT)
with open(os.path.join(OUT, 'filelist.txt'), 'w', encoding='utf-8') as f:
    for r in rows:
        f.write(r['image_path'] + '\n')
    f.write('meta/train_clean.csv\n')
    f.write('meta/callig_id_map.json\nmeta/callig_script_map.json\n')
    f.write('meta/char_id_map.json\nmeta/script_id_map.json\n')
    f.write('CLEANED_DATASET_REPORT.md\n')
    f.write('unify_and_clean_raw_dataset.py\n')

print('STRICT pairs:')
for k in sorted(STRICT):
    print('  %-8s %s  %d' % (k[0], k[1], bypair.get(k, 0)))
print('extra 草:')
for (w, s), n in sorted(bypair.items()):
    if s == '草' and (w, s) not in STRICT:
        print('  %-8s %s  %d' % (w, s, n))
print('rows=%d bytes=%d (%.2f GiB) missing=%d' % (len(rows), total, total/2**30, missing))
print('sources:', dict(collections.Counter(r['source'] for r in rows)))
print('out:', OUT)
