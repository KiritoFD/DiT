import argparse,json,time,types,gc
from pathlib import Path
import torch
from PIL import Image,ImageOps
from diffusers import Flux2KleinPipeline
p=argparse.ArgumentParser();p.add_argument('--batches',required=True);p.add_argument('--rank',required=True);a=p.parse_args()
root=Path('assets/klein_quality256_capacity');jobs=json.loads((root/'jobs.json').read_text())
torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.91)
pipe=Flux2KleinPipeline.from_pretrained('/model/ModelScope/black-forest-labs/FLUX.2-klein-4B',torch_dtype=torch.bfloat16,local_files_only=True).to('cuda')
pipe.vae.enable_tiling();pipe.set_progress_bar_config(disable=True)
original=pipe.prepare_image_latents
def paired(self,images,batch_size,generator,device,dtype):
 assert len(images)==batch_size
 pairs=[original([im],1,None,device,dtype) for im in images]
 return torch.cat([x[0] for x in pairs],0),torch.cat([x[1] for x in pairs],0)
pipe.prepare_image_latents=types.MethodType(paired,pipe)
records=[]
for n in map(int,a.batches.split(',')):
 batch=jobs[:n]
 images=[ImageOps.pad(Image.open(j['input_path']).convert('RGB'),(256,256),method=Image.Resampling.LANCZOS,color='white') for j in batch]
 for trial in range(2):
  torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.perf_counter()
  try:
   with torch.inference_mode():
    outputs=pipe(image=images,prompt=[j['prompt'] for j in batch],height=256,width=256,num_inference_steps=4,guidance_scale=1.,generator=[torch.Generator('cuda').manual_seed(90) for j in batch]).images
   torch.cuda.synchronize();seconds=time.perf_counter()-t;t=time.perf_counter()
   folder=root/f'save_test{a.rank}';folder.mkdir(exist_ok=True)
   for k,im in enumerate(outputs):im.save(folder/f'{k:04d}.png')
   save=time.perf_counter()-t
   r=dict(batch=n,trial=trial,seconds=seconds,per_image=seconds/n,save_seconds=save,total_per_image=(seconds+save)/n,peak_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
   del outputs
  except torch.OutOfMemoryError as e:
   r=dict(batch=n,trial=trial,status='OOM',message=str(e)[:300]);records.append(r);print(json.dumps(r),flush=True);(root/f'capacity{a.rank}.json').write_text(json.dumps(records,indent=2));raise SystemExit(0)
  records.append(r);print(json.dumps(r),flush=True);(root/f'capacity{a.rank}.json').write_text(json.dumps(records,indent=2))
  gc.collect();torch.cuda.empty_cache()