"""Original S4 VAE coordinates, real GT cache, character-disjoint holdouts."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from .metrics import morphology

ROOT=Path('assets/writer_specialist_binary_20261117')
TOP=Path('assets/new8_20261115')
BANK=Path('assets/moss_recovery_20261116/data_binary')
BASE=TOP/'runs/S4_binary_scratch/checkpoints/0030000.pt'
SF=.17382337054525954
SHIFT=1.227033472576295
VAE='pretrained_models/sd-vae-ft-ema'


def read_csv(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)


def raw_image(row):
    return np.array(Image.open(row['image_path']).convert('RGB').resize((256,256),Image.Resampling.LANCZOS))


def image(row):
    """Original S4 target contract: grayscale threshold128, pure black/white."""
    gray=np.asarray(Image.fromarray(raw_image(row)).convert('L'))
    return np.repeat(np.where(gray>=128,255,0).astype(np.uint8)[:,:,None],3,2)


def load_vae():
    from diffusers import AutoencoderKL
    return AutoencoderKL.from_pretrained(VAE,torch_dtype=torch.float32).cuda().eval().requires_grad_(False)


def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'data/READY.json').exists():return
    train=read_csv(TOP/'train.csv');test=read_csv(TOP/'eval/eval_test200.csv')
    rows=[];splits={};digest_cache={}
    def digest(r):
        path=r['image_path']
        if path not in digest_cache:digest_cache[path]=hashlib.sha256(image(r).tobytes()).hexdigest()
        return digest_cache[path]
    for writer,priority in ((3,'持樂檣'),(6,'來倫')):
        tr=[r for r in train if int(r['calligrapher_id'])==writer]
        te=[r for r in test if int(r['calligrapher_id'])==writer]
        candidates=sorted(te+tr,key=lambda r:(r['character'] not in priority,r not in te,int(r['img_id'])))
        selected=[];chars=set();hashes=set()
        for r in candidates:
            if r['character'] in chars or digest(r) in hashes:continue
            selected.append(r);chars.add(r['character']);hashes.add(digest(r))
            if len(selected)==32:break
        # Existing test200 characters are excluded even if not selected for the panel.
        excluded=chars|{r['character'] for r in te}
        held_hashes=hashes|{digest(r) for r in te}
        eligible=[];seen=set()
        for r in tr:
            if r['character'] in excluded or digest(r) in held_hashes or digest(r) in seen:continue
            eligible.append(r);seen.add(digest(r))
        ti=list(range(len(rows),len(rows)+len(eligible)));rows+=eligible
        vi=list(range(len(rows),len(rows)+len(selected)));rows+=selected
        splits[str(writer)]=dict(train=ti,valid=vi,heldout_characters=sorted(excluded),
                                train_rows=len(eligible),valid_rows=len(selected))
        assert not {rows[i]['character'] for i in ti}&{rows[i]['character'] for i in vi}
    out=ROOT/'data';out.mkdir(exist_ok=True)
    for r in rows:r['source_image_sha256']=digest(r)
    save_json(out/'rows.json',rows);save_json(out/'split.json',splits)
    vae=load_vae()
    lat=np.lib.format.open_memmap(out/'latents.npy',mode='w+',dtype=np.float16,shape=(len(rows),4,32,32))
    pixels=np.lib.format.open_memmap(out/'pixels.npy',mode='w+',dtype=np.uint8,shape=(len(rows),256,256,3))
    audit=[];boards={3:[],6:[]}
    audit_ids=set(i for s in splits.values() for i in s['valid'])
    with torch.no_grad():
        for start in range(0,len(rows),16):
            ids=list(range(start,min(start+16,len(rows))))
            arr=np.stack([image(rows[i]) for i in ids]);pixels[ids]=arr
            x=torch.from_numpy(arr).permute(0,3,1,2).cuda().float()/127.5-1
            auditing=any(i in audit_ids for i in ids)
            with torch.autocast('cuda',dtype=torch.float16):
                z=(vae.encode(x).latent_dist.mode()-SHIFT)*SF
                rb=vae.decode(z/SF+SHIFT).sample if auditing else None
                if auditing:
                    raw_arr=np.stack([raw_image(rows[i]) for i in ids])
                    raw_x=torch.from_numpy(raw_arr).permute(0,3,1,2).cuda().float()/127.5-1
                    za=(vae.encode(raw_x).latent_dist.mode()-SHIFT)*SF
                    rec=vae.decode(za/SF+SHIFT).sample
            lat[ids]=z.cpu().half().numpy()
            if auditing:rec=((rec.float().cpu().permute(0,2,3,1).clamp(-1,1)+1)*127.5).byte().numpy()
            if rb is not None:rb=((rb.float().cpu().permute(0,2,3,1).clamp(-1,1)+1)*127.5).byte().numpy()
            for j,i in enumerate(ids):
                if i not in audit_ids:continue
                row=rows[i];w=int(row['calligrapher_id'])
                gt=np.asarray(Image.fromarray(raw_arr[j]).convert('L'))/255
                reconstruction=np.asarray(Image.fromarray(rec[j]).convert('L'))/255
                bw=(gt>=.5).astype(float)
                br=np.asarray(Image.fromarray(rb[j]).convert('L'))/255
                audit.append(dict(img_id=row['img_id'],writer=w,script=int(row['script_id']),character=row['character'],
                                  raw=morphology(gt,reconstruction),binary=morphology(bw,br)))
                if len(boards[w])<12:
                    strip=Image.new('RGB',(4*256,280),'white');d=ImageDraw.Draw(strip)
                    d.text((5,3),f"W{w} ID {row['img_id']}: raw | roundtrip | binary | roundtrip",fill='black')
                    for c,im in enumerate((raw_arr[j],rec[j],arr[j],rb[j])):
                        strip.paste(Image.fromarray(im),(c*256,24))
                    boards[w].append(strip)
            if start%256==0:print(f'encode {start}/{len(rows)}',flush=True)
    lat.flush();pixels.flush()
    for w,strips in boards.items():
        board=Image.new('RGB',(1024,280*len(strips)),'white')
        for k,strip in enumerate(strips):board.paste(strip,(0,280*k))
        board.save(ROOT/f'P0_writer{w}.png')
    save_json(ROOT/'P0_metrics.json',audit)
    summary={}
    for w in (3,6):
        summary[str(w)]={mode:{k:np.mean([a[mode][k] for a in audit if a['writer']==w],axis=0).tolist()
                                  for k in audit[0][mode]} for mode in ('raw','binary')}
    save_json(ROOT/'P0_summary.json',summary)
    save_json(out/'READY.json',dict(rows=len(rows),splits=splits,vae=VAE,SF=SF,SHIFT=SHIFT,
                                  target='original S4 binary GT, threshold128; no Klein',base=str(BASE)))
    print(json.dumps(summary),flush=True)


class Data:
    def __init__(self):
        self.rows=json.loads((ROOT/'data/rows.json').read_text())
        self.split=json.loads((ROOT/'data/split.json').read_text())
        self.z=np.load(ROOT/'data/latents.npy',mmap_mode='r')
        self.pixels=np.load(ROOT/'data/pixels.npy',mmap_mode='r')
        keys=json.loads((BANK/'glyph_keys.json').read_text())
        lookup={(int(s),c):i for i,(s,c) in enumerate(keys)}
        self.gids=np.array([lookup[int(r['script_id']),r['character']] for r in self.rows])
        self.clean=torch.from_numpy(np.load(BANK/'clean.npy')).float()/255
        self.glyph=torch.from_numpy(np.load(BANK/'eval_glyph.npy')).float()/255
        self.bank=torch.load(BANK/'std_bank.pt',map_location='cpu',weights_only=True,mmap=True)['variants']
        identity=torch.load(BANK/'std_bank.pt',map_location='cpu',weights_only=True,mmap=True)
        assert [(int(s),c) for s,c in identity['keys']]==[(int(s),c) for s,c in keys]
        raw=torch.load(BANK/'std_hr.pt',map_location='cpu',weights_only=True,mmap=True)
        assert identity['source_index_sha256']==raw['source_index_sha256']

    def batch(self,ids,strong=False,images=False):
        gids=torch.from_numpy(self.gids[ids]);g=self.glyph[gids].clone()
        if strong:
            tiers=torch.multinomial(torch.tensor([.2,.25,.4,.15]),len(ids),replacement=True)
            g=self.clean[gids].clone()
            for tier in (1,2,3):
                mask=tiers==tier
                if mask.any():
                    picked=self.bank[gids[mask],tier-1,torch.randint(self.bank.shape[2],(int(mask.sum()),))].float()
                    if self.bank.dtype==torch.uint8:picked=picked/255
                    g[mask]=picked
        z=torch.from_numpy(np.array(self.z[ids],copy=True)).cuda().float()
        w=torch.tensor([int(self.rows[i]['calligrapher_id']) for i in ids],device='cuda')
        s=torch.tensor([{0:0,3:1,8:2}[int(self.rows[i]['script_id'])] for i in ids],device='cuda')
        x=torch.from_numpy(np.array(self.pixels[ids],copy=True)).permute(0,3,1,2).cuda().float()/127.5-1 if images else None
        return z,g.cuda(),w,s,x


if __name__=='__main__':prepare()
