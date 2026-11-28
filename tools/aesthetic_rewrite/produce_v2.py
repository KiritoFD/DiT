import argparse,json,time,types
from pathlib import Path
from datetime import datetime,timezone
import torch
from PIL import Image,ImageOps
from diffusers import Flux2KleinPipeline
p=argparse.ArgumentParser();p.add_argument('--rank',type=int);a=p.parse_args()
root=Path('assets/aesthetic_klein4b_v2_10pct');jobs=json.loads((root/'jobs.json').read_text())[a.rank::2]
for d in ('native1024','train256','metadata'):(root/d).mkdir(exist_ok=True)
pending=[j for j in jobs if not (root/'metadata'/f"{j['img_id']}.json").exists()]
torch.set_num_threads(4)
pipe=Flux2KleinPipeline.from_pretrained('/model/ModelScope/black-forest-labs/FLUX.2-klein-4B',torch_dtype=torch.bfloat16,local_files_only=True).to('cuda')
pipe.vae.enable_tiling();pipe.set_progress_bar_config(disable=True)
original=pipe.prepare_image_latents
def paired(self,images,batch_size,generator,device,dtype):
 assert len(images)==batch_size
 pairs=[original([im],1,None,device,dtype) for im in images]
 return torch.cat([x[0] for x in pairs],0),torch.cat([x[1] for x in pairs],0)
pipe.prepare_image_latents=types.MethodType(paired,pipe)
completed=len(jobs)-len(pending);times=[]
for start in range(0,len(pending),4):
 batch=pending[start:start+4]
 images=[ImageOps.pad(Image.open(j['input_path']).convert('RGB'),(1024,1024),method=Image.Resampling.LANCZOS,color='white') for j in batch]
 torch.cuda.synchronize();t=time.perf_counter()
 with torch.inference_mode():outputs=pipe(image=images,prompt=[j['prompt'] for j in batch],height=1024,width=1024,num_inference_steps=4,guidance_scale=1.,generator=[torch.Generator('cuda').manual_seed(90) for j in batch]).images
 torch.cuda.synchronize();secs=time.perf_counter()-t
 assert len(outputs)==len(batch)
 for j,im in zip(batch,outputs):
  stem=j['img_id'];im.save(root/'native1024'/f'{stem}.png');im.resize((256,256),Image.Resampling.LANCZOS).save(root/'train256'/f'{stem}.png')
  record=dict(j,status='candidate',model='FLUX.2-klein-4B',steps=4,guidance=1,batch=len(batch),batch_inference_seconds=secs,created_utc=datetime.now(timezone.utc).isoformat())
  (root/'metadata'/f'{stem}.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
 completed+=len(batch);times.append(secs/len(batch))
 progress=dict(rank=a.rank,completed=completed,target=len(jobs),batch_seconds=secs,seconds_per_image=sum(times[-10:])/len(times[-10:]))
 (root/f'progress{a.rank}.json').write_text(json.dumps(progress,indent=2));print(json.dumps(progress),flush=True)
(root/f'DONE{a.rank}.json').write_text(json.dumps(dict(completed=completed,target=len(jobs))))