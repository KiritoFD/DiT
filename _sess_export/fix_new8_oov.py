# -*- coding: utf-8 -*-
"""Drop rows whose (script,char) has no TTF coverage; rebuild contiguous tables.

四个 OOV：楷/行/草 的 𢃄、𦗟。不伪造字形、不留零条件。
"""
import csv, json, os, hashlib
ROOT = '/root/Workspace/xy/DiT'
OUT = os.path.join(ROOT, 'assets/new8_20261115')
DROP = {('𢃄'), ('𦗟')}
FIELDS = ['img_id','image_path','calligrapher','calligrapher_id','script','script_id',
          'character','character_id','slot_name','pair_id','source','max_stroke_width',
          'is_inverted','ink_ratio','generic','tag']
rows = list(csv.DictReader(open(os.path.join(OUT,'train.csv'),encoding='utf-8-sig')))
keep = [r for r in rows if r['character'] not in DROP]
print('rows',len(rows),'->',len(keep),'dropped',len(rows)-len(keep))
chars = sorted({r['character'] for r in keep}); CID={c:i for i,c in enumerate(chars)}
slots={}; by_pair={}; by_tag={}; by_source={}
with open(os.path.join(OUT,'train.csv'),'w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader()
    for r in keep:
        r['character_id']=CID[r['character']]
        slot=f"{r['calligrapher']}_{r['script']}"
        r['pair_id']=slots.setdefault(slot,len(slots))
        w.writerow(r)
        by_pair[(r['calligrapher'],r['script'])]=by_pair.get((r['calligrapher'],r['script']),0)+1
        by_tag[r['tag']]=by_tag.get(r['tag'],0)+1
        by_source[r['source']]=by_source.get(r['source'],0)+1
def dump(n,o):
    json.dump(o,open(os.path.join(OUT,n),'w',encoding='utf-8'),ensure_ascii=False,indent=1)
dump('char_remap.json',{str(v):v for v in CID.values()})
S=json.load(open(os.path.join(OUT,'summary.json'),encoding='utf-8'))
S.update(n_rows=len(keep),n_chars=len(chars),n_slots=len(slots),
         by_pair={f'{a}_{b}':n for (a,b),n in sorted(by_pair.items())},
         by_tag=by_tag,by_source=by_source,
         oov_dropped=sorted(DROP))
S['train_csv_sha256']=hashlib.sha256(open(os.path.join(OUT,'train.csv'),'rb').read()).hexdigest()
dump('summary.json',S)
print('chars',len(chars),'slots',len(slots),'sha',S['train_csv_sha256'])
