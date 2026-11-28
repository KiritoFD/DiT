# -*- coding: utf-8 -*-
"""Build std_bbox64 glyph store for the NEW 8-writer dataset.

S4 旧 std_bbox64 只有 raw script 0/3/4（楷/行/隶），新协议加入草=8。
这里从训练集实际 (script, char) 对生成 64x64 标准字形 PNG：
  · 楷/行/隶：直接复用 4090 打包过来的 std_bbox64 同名文件
  · 草：用同一字符的「行」字形作占位会造假，故明确拒绝；改为从清洗库里
        取该 (草,字) 的**真实样本**缩放为 64x64（这是内容条件，不是风格标签）。
输出 index.csv + PNG；覆盖断言用 src/utils/std_soft_glyph.StdSoftGlyphStore。
"""
import argparse, csv, os, shutil, collections
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('--csv', default='assets/new8_20261115/train.csv')
p.add_argument('--old-store', default='assets/generic48_kxl_top10_20261022/std_bbox64')
p.add_argument('--out', default='assets/new8_20261115/std_bbox64')
a = p.parse_args()

RAW = {'楷': 0, '行': 3, '草': 8, '隶': 11}
os.makedirs(a.out, exist_ok=True)
rows = list(csv.DictReader(open(a.csv, encoding='utf-8-sig')))

# old store index: (raw_sid, char) -> rel png
old = {}
with open(os.path.join(a.old_store, 'index.csv'), encoding='utf-8') as f:
    hdr = next(csv.reader(f))
    for r in csv.DictReader(open(os.path.join(a.old_store, 'index.csv'), encoding='utf-8')):
        sid = int(r['script_id']); ch = r.get('character') or r.get('char')
        rel = r.get('path') or r.get('image_path') or r.get('png')
        if ch and rel: old[(sid, ch)] = rel

out_idx = []; n_copy = 0; n_real = 0; n_missing = 0
for r in rows:
    sid = int(r['script_id']); ch = r['character']
    key = (sid, ch)
    dst_rel = f'{sid}/U+{ord(ch[0]):05X}.png'
    dst = os.path.join(a.out, dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if key in old:
        src = os.path.join(a.old_store, old[key])
        if os.path.isfile(src):
            shutil.copyfile(src, dst); n_copy += 1
        else:
            n_missing += 1
    elif sid == RAW['草']:
        # 真实草书样本（256x256 清洗图）BOX 缩到 64x64，ink=255/background=0
        src = r['image_path']
        if os.path.isfile(src):
            im = Image.open(src).convert('L')
            im = im.point(lambda v: 255 if v < 128 else 0)
            im.resize((64, 64), Image.BOX).save(dst)
            n_real += 1
        else:
            n_missing += 1
    else:
        n_missing += 1
    out_idx.append((sid, ch, dst_rel))

# 去重写 index.csv（同一 (sid,char) 只需一条）
seen = set(); uniq = []
for sid, ch, rel in out_idx:
    if (sid, ch) in seen: continue
    seen.add((sid, ch)); uniq.append((sid, ch, rel))
with open(os.path.join(a.out, 'index.csv'), 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f); w.writerow(['script_id', 'character', 'path'])
    w.writerows(uniq)

print('pairs', len(uniq), 'copied', n_copy, 'real_cursive', n_real, 'missing', n_missing)
print('out', a.out)
