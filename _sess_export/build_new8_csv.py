# -*- coding: utf-8 -*-
"""Build the NEW training CSV + remap tables for S4-protocol finetuning.

新协议（用户 2026-11-15 确认）：
  · 8 个书家，从 0 起连续编号；旧 S4 的 10-writer embedding 不继承语义
  · 全部 16,437 张（严格配对 + 额外草书）
  · 书体：楷/行/草/隶 -> 0/1/2/3（草书是新增条件槽，S4 原为 3 体）
  · script_raw_id 用清洗表原始值 楷=0 / 行=3 / 草=8 / 隶=11
  · 字表从本训练集实际字符生成，character_id 为 0..n_chars-1

输出目录: <repo>/assets/new8_20261115/
  train.csv       训练主表（字段对齐 p2_train.csv）
  char_remap.json / callig_remap.json / font_remap.json
  writer_names.json / script_names.json / summary.json
"""
import csv, json, os, collections, hashlib

ROOT = '/root/Workspace/xy/DiT'
SEL = os.path.join(ROOT, 'data/selection_8writers/selection/manifest.csv')
OUT = os.path.join(ROOT, 'assets/new8_20261115')
os.makedirs(OUT, exist_ok=True)

WRITERS = ['颜真卿', '王羲之', '欧阳询', '宋徽宗', '苏轼', '黄庭坚', '怀素', '米芾']
WID = {w: i for i, w in enumerate(WRITERS)}
SCRIPTS = {'楷': 0, '行': 1, '草': 2, '隶': 3}
RAW_SCRIPT = {'楷': 0, '行': 3, '草': 8, '隶': 11}

# char table built from the selection itself (deterministic order)
rows = []
with open(SEL, encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        w = r['calligrapher']
        s = r['script']
        assert w in WID, f'unknown writer {w}'
        assert s in SCRIPTS, f'unexpected script {s}'
        rows.append(r)

chars = sorted({r['character'] for r in rows})
CID = {c: i for i, c in enumerate(chars)}

FIELDS = ['img_id', 'image_path', 'calligrapher', 'calligrapher_id', 'script',
          'script_id', 'character', 'character_id', 'slot_name', 'pair_id',
          'source', 'max_stroke_width', 'is_inverted', 'ink_ratio',
          'generic', 'tag']

slot_ids = {}
by_pair = collections.Counter()
by_tag = collections.Counter()
by_source = collections.Counter()
missing = 0
out_path = os.path.join(OUT, 'train.csv')
with open(out_path, 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    for r in rows:
        name = r['calligrapher']
        s = r['script']
        wid = WID[name]
        sid = SCRIPTS[s]
        slot = f'{name}_{s}'
        pid = slot_ids.setdefault(slot, len(slot_ids))
        img = r['image_path']
        fp = os.path.join(ROOT, 'data/selection_8writers', img)
        if not os.path.isfile(fp):
            missing += 1
            continue
        w.writerow({
            'img_id': r['img_id'],
            'image_path': os.path.join('data/selection_8writers', img),
            'calligrapher': name,
            'calligrapher_id': wid,
            'script': s,
            'script_id': RAW_SCRIPT[s],       # raw id, font_remap maps to model id
            'character': r['character'],
            'character_id': CID[r['character']],
            'slot_name': slot,
            'pair_id': pid,
            'source': r['source'],
            'max_stroke_width': r['max_stroke_width'],
            'is_inverted': r['is_inverted'],
            'ink_ratio': r['ink_ratio'],
            'generic': 0,
            'tag': r['tag'],
        })
        by_pair[(name, s)] += 1
        by_tag[r['tag']] += 1
        by_source[r['source']] += 1

# remap tables consumed by src/unet/data.py::loader
def dump(name, obj):
    with open(os.path.join(OUT, name), 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)

dump('callig_remap.json', {str(i): i for i in range(len(WRITERS))})
# font_remap keys are RAW script ids from train.csv; values are contiguous model ids
dump('font_remap.json', {str(RAW_SCRIPT[s]): i for s, i in SCRIPTS.items()})
dump('char_remap.json', {str(v): v for v in CID.values()})
dump('writer_names.json', {str(v): k for k, v in WID.items()})
dump('script_names.json', {str(RAW_SCRIPT[s]): s for s in SCRIPTS})

summary = dict(
    protocol='new8_from_s4',
    n_rows=len(rows) - missing,
    n_writers=len(WRITERS),
    n_scripts=len(SCRIPTS),
    n_chars=len(chars),
    n_slots=len(slot_ids),
    writers=WRITERS,
    script_model_ids=SCRIPTS,
    script_raw_ids=RAW_SCRIPT,
    char_id_note='character_id is already contiguous; char_remap is identity',
    writer_id_note='new contiguous ids; old S4 10-writer embedding semantics are NOT inherited',
    by_pair={f'{a}_{b}': n for (a, b), n in sorted(by_pair.items())},
    by_tag=dict(by_tag),
    by_source=dict(by_source),
    missing_files=missing,
    csv=out_path,
)
dump('summary.json', summary)

with open(out_path, 'rb') as f:
    summary['train_csv_sha256'] = hashlib.sha256(f.read()).hexdigest()
dump('summary.json', summary)

print('rows', summary['n_rows'], 'writers', len(WRITERS), 'scripts', len(SCRIPTS),
      'chars', len(chars), 'slots', len(slot_ids), 'missing', missing)
print('by_tag', dict(by_tag))
print('csv_sha', summary['train_csv_sha256'])
print('out', OUT)
