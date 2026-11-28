"""Check exported cohort and produce fixed, label-stratified before/after sheets."""
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('/root/Workspace/DiT')
META = ROOT/'assets/top8_clean_v5_final2_20261128'


def main():
    with (META/'manifest_all.csv').open(encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    train = [r for r in rows if r['disposition']=='train']
    files = list(Path('/root/Workspace/jdj/top8_clean_v5_final2_20261128/train').rglob('*.png'))
    assert len(files)==len(train)==len({r['image_path'] for r in train})
    assert all(Path(r['image_path']).is_file() and float(r['sample_weight'])>0 for r in train)
    assert all(not (r['calligrapher'] in {'颜真卿','欧阳询'} and r['script']=='行') for r in train)
    assert all(not r['reject_reasons'] and not r['review_flags'] for r in train)
    assert len({r['pixel_sha256'] for r in train})==len(train)
    # Only original-new bytes are retained; cleaned legacy pixels have new hashes.
    examples = []
    rng = random.Random(20261128)
    for cohort in ('flux','new'):
        for writer in sorted({r['calligrapher'] for r in train}):
            pool=[r for r in train if r['dataset_group']==cohort and r['calligrapher']==writer]
            examples.extend(rng.sample(pool, min(2,len(pool))))
    font=ImageFont.truetype(str(ROOT/'tools/fonts/candidate_fonts/simfang.ttf'),20)
    for page in range((len(examples)+7)//8):
        selected=examples[page*8:(page+1)*8]
        canvas=Image.new('RGB',(1080,8*290),'#e4e4e4')
        draw=ImageDraw.Draw(canvas)
        for index,row in enumerate(selected):
            y=index*290
            source=Path(row['source_image_path'])
            if not source.is_absolute(): source=ROOT/source
            candidate=Path(row['image_path'])
            before=Image.open(source).convert('RGB')
            after=Image.open(candidate).convert('RGB')
            canvas.paste(before,(0,y+28));canvas.paste(after,(260,y+28))
            draw.text((0,y),f"{row['dataset_group']} {row['calligrapher']}/{row['script']}/{row['character']} id={row['img_id']}",font=font,fill='black')
            draw.text((530,y+45),'Left: training source / Right: final',font=font,fill='black')
            draw.text((530,y+80),f"CC={row['components']} tiny<50={row['tiny_components_lt50']}",font=font,fill='black')
            draw.text((530,y+115),row['processing'],font=font,fill='black')
            if row['dataset_group']=='new':
                assert np.array_equal(np.asarray(before),np.asarray(after))
        canvas.save(META/f'comparison_{page+1:02d}.png')
    flagged = [r for r in rows if r['disposition']!='train' and 'image_path' in r]
    # Fixed-seed, stratified inspection sheet of rejected and review images.
    inspect=[]
    for disposition in ('rejected','review'):
        cohort=[r for r in flagged if r['disposition']==disposition]
        for group in ('flux','new'):
            part=[r for r in cohort if r['dataset_group']==group]
            inspect.extend(rng.sample(part,min(16,len(part))))
    for page in range((len(inspect)+7)//8):
        selected=inspect[page*8:(page+1)*8]
        canvas=Image.new('RGB',(1080,8*290),'#e4e4e4'); draw=ImageDraw.Draw(canvas)
        for index,row in enumerate(selected):
            y=index*290; im=Image.open(row['image_path']).convert('RGB')
            canvas.paste(im,(0,y+28))
            draw.text((0,y),f"{row['disposition']} {row['dataset_group']} {row['calligrapher']}/{row['script']}/{row['character']} id={row['img_id']}",font=font,fill='black')
            draw.text((530,y+45),row['reject_reasons'][:72] or row['review_flags'][:72],font=font,fill='black')
            draw.text((530,y+80),f"CC={row.get('components','')} tiny<50={row.get('tiny_components_lt50','')}",font=font,fill='black')
        canvas.save(META/f'review_rejected_{page+1:02d}.png')
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
              for p in META.glob('*.csv')}
    check=dict(train_rows=len(train),train_png_count=len(files),
               unique_train_pixel_hashes=len({r['pixel_sha256'] for r in train}),
               sample_before_after_pairs=len(examples),
               sampled_review_or_rejected=len(inspect),
               input_zero_weight_rows=sum(float(r['sample_weight'])<=0 for r in rows),
               dispositions=dict(Counter(r['disposition'] for r in rows)),
               manifest_sha256=manifest)
    (META/'verification.json').write_text(json.dumps(check,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(check,ensure_ascii=False),flush=True)


if __name__=='__main__': main()
