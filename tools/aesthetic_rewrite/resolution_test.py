import argparse,json,time,types
from pathlib import Path
import torch
from PIL import Image,ImageOps
from diffusers import Flux2KleinPipeline
p=argparse.ArgumentParser();p.add_argument('--resolution',type=int,required=True);a=p.parse_args();res=a.resolution
root=Path('assets/klein_quality_resolution10');out=root/str(res);out.mkdir(exist_ok=True)
jobs=json.loads((root/'jobs.json').read_text())
torch.set_num_threads(4)
pipe=Flux2KleinPipeline.from_pretrained('/model/ModelScope/black-forest-labs/FLUX.2-klein-4B',torch_dtype=torch.bfloat16,local_files_only=True).to('cuda')
pipe.set_progress_bar_config(disable=True);pipe.vae.enable_tiling()
original=pipe.prepare_image_latents
def paired(self,images,batch_size,generator,device,dtype):
 assert len(images)==batch_size
 pairs=[original([im],1,None,device,dtype) for im in images]
 return torch.cat([x[0] for x in pairs],0),torch.cat([x[1] for x in pairs],0)
pipe.prepare_image_latents=types.MethodType(paired,pipe)
records=[]
for start in (0,8):
 batch=jobs[start:start+8]
 images=[ImageOps.pad(Image.open(j['input_path']).convert('RGB'),(res,res),method=Image.Resampling.LANCZOS,color='white') for j in batch]
 torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.perf_counter()
 with torch.inference_mode():
  outputs=pipe(image=images,prompt=[j['prompt'] for j in batch],height=res,width=res,num_inference_steps=4,guidance_scale=1.,generator=[torch.Generator('cuda').manual_seed(90) for j in batch]).images
 torch.cuda.synchronize();seconds=time.perf_counter()-t
 assert len(outputs)==len(batch)
 for j,im in zip(batch,outputs):
  assert im.size==(res,res),im.size
  im.save(out/f"{j['img_id']}.png")
 record=dict(resolution=res,batch=len(batch),seconds=seconds,seconds_per_image=seconds/len(batch),peak_GiB=torch.cuda.max_memory_allocated()/2**30)
 records.append(record);print(json.dumps(record),flush=True)
(out/'results.json').write_text(json.dumps(dict(resolution=res,n=10,steps=4,guidance=1,seed=90,input_resolution=res,batches=records),indent=2))