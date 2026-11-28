import argparse,json,time,types
from pathlib import Path
import torch
from PIL import Image,ImageOps
from diffusers import Flux2KleinPipeline
p=argparse.ArgumentParser();p.add_argument('--batch',type=int);a=p.parse_args()
root=Path('assets/aesthetic_klein4b_20261116');rows=json.loads((root/'jobs.json').read_text())[::2][:a.batch]
new='允许笔画细节如飞白噪点与原图有所不同但不要改变字的结构，不需要逐像素复制'
for r in rows:
 r['prompt']=r['prompt'].replace('轻微优化笔锋与墨色，尽量保持原有笔画轮廓和整体布局','适度的艺术性重写').replace('允许笔画形态与原图有所不同，不需要逐像素复制',new).split('不要更换汉字')[0].strip()
torch.set_num_threads(4)
pipe=Flux2KleinPipeline.from_pretrained('/model/ModelScope/black-forest-labs/FLUX.2-klein-4B',torch_dtype=torch.bfloat16,local_files_only=True).to('cuda')
pipe.set_progress_bar_config(disable=True);pipe.vae.enable_tiling()
original=pipe.prepare_image_latents
def paired(self,images,batch_size,generator,device,dtype):
 assert len(images)==batch_size
 pairs=[original([im],1,None,device,dtype) for im in images]
 return torch.cat([x[0] for x in pairs],0),torch.cat([x[1] for x in pairs],0)
pipe.prepare_image_latents=types.MethodType(paired,pipe)
images=[ImageOps.pad(Image.open(r['input_path']).convert('RGB'),(1024,1024),method=Image.Resampling.LANCZOS,color='white') for r in rows]
records=[]
for trial in range(2):
 torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.perf_counter()
 with torch.inference_mode():
  result=pipe(image=images,prompt=[r['prompt'] for r in rows],height=1024,width=1024,num_inference_steps=4,guidance_scale=1.,generator=[torch.Generator('cuda').manual_seed(90) for _ in rows]).images
 torch.cuda.synchronize();seconds=time.perf_counter()-t
 r=dict(batch=a.batch,trial=trial,seconds=seconds,per_image=seconds/a.batch,peak_GiB=torch.cuda.max_memory_allocated()/2**30,outputs=len(result),paired_references=True)
 records.append(r);(root/f'batch{a.batch}_speed.json').write_text(json.dumps(records,indent=2));print(json.dumps(r),flush=True)