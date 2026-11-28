"""Encode generated training images in the existing S4 latent coordinates."""
import csv,json,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from diffusers import AutoencoderKL
from tools.encode_aug_latents import _AugImageDataset
root=Path('assets/klein_quality256_capacity')
rows=list(csv.DictReader(open('assets/new8_20261115/train.csv',encoding='utf-8-sig')))
for r in rows:
 r['image_path']=str(root/'train256'/f"{r['img_id']}.png")
 assert Path(r['image_path']).exists() and (root/'metadata'/f"{r['img_id']}.json").exists()
assert len(rows)==16228 and len({r['img_id'] for r in rows})==16228
csvpath=root/'train_enhanced.csv'
with csvpath.open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
contract=json.loads(Path('assets/new8_20261115/latents_binary/PROVENANCE.json').read_text())
sf,shift=contract['scaling_factor'],contract['shift_factor']
out=root/'latents_s4';out.mkdir(exist_ok=True)
assert not list(out.glob('shard_*.npz')),'Existing shards: do not overwrite'
torch.set_num_threads(4)
vae=AutoencoderKL.from_pretrained(contract['vae_dir'],local_files_only=True).cuda().eval().requires_grad_(False)
ds=_AugImageDataset(rows,'.',256)
dl=DataLoader(ds,batch_size=64,num_workers=4,pin_memory=True,shuffle=False)
latbuf=[];idbuf=[];names=[];shard=0;count=0;start=time.monotonic()
def flush():
 global shard,latbuf,idbuf,names
 if not latbuf:return
 np.savez(out/f'shard_{shard:05d}.npz',latents=np.stack(latbuf).astype(np.float16),img_ids=np.asarray(idbuf,dtype=np.int64),names=np.asarray(names))
 shard+=1;latbuf=[];idbuf=[];names=[]
with torch.inference_mode():
 for imgs,ids,ns,ok in dl:
  assert bool(ok.all()),'Unreadable generated image'
  with torch.autocast('cuda',dtype=torch.float16):
   z=(vae.encode(imgs.cuda(non_blocking=True)).latent_dist.mode()-shift)*sf
  arr=z.float().cpu().numpy()
  assert np.isfinite(arr).all()
  for k in range(len(arr)):
   latbuf.append(arr[k]);idbuf.append(int(ids[k]));names.append(str(ns[k]));count+=1
   if len(latbuf)==5120:flush()
  if count%1280==0:print('ENCODED',count,len(rows),flush=True)
flush()
all_ids=[]
for p in sorted(out.glob('shard_*.npz')):
 with np.load(p) as d:
  assert d['latents'].shape[1:]==(4,32,32)
  all_ids.extend(d['img_ids'].tolist())
assert all_ids==[int(r['img_id']) for r in rows]
prov=dict(contract,source_csv=str(csvpath),shards_dir=str(out),n_shards=shard,n_rows=count,scaling_factor_arg='inherited_from_existing_S4_checkpoint',raw_mean_measured=None,raw_std_measured=None,created=time.strftime('%F %T'),seconds=time.monotonic()-start,coordinate_reference='assets/new8_20261115/latents_binary/PROVENANCE.json',image_preprocessing='generated RGB256, no additional binarization',dtype='float16',shape=[count,4,32,32])
(out/'PROVENANCE.json').write_text(json.dumps(prov,indent=2))
(root/'ENCODE_DONE.json').write_text(json.dumps(dict(rows=count,shards=shard,seconds=time.monotonic()-start,unique_ids=True,all_finite=True),indent=2))
print('ENCODE_DONE',count,shard,time.monotonic()-start,flush=True)