import json,time,sys
from pathlib import Path
import torch
from PIL import Image,ImageOps
from diffusers import QwenImageEditPlusPipeline
sys.path.insert(0,'tools/aesthetic_rewrite')
from prompts import make_prompt
root=Path('assets/aesthetic_top8_20261116')
row=json.loads((root/'cohort.json').read_text())[0]
torch.set_num_threads(4)
torch.cuda.set_per_process_memory_fraction(.90)
pipe=QwenImageEditPlusPipeline.from_pretrained('/model/HuggingFace/ovedrive/Qwen-Image-Edit-2511-4bit',torch_dtype=torch.bfloat16,local_files_only=True).to('cuda')
pipe.vae.enable_tiling();pipe.set_progress_bar_config(disable=True)
image=ImageOps.pad(Image.open(row['source_path']).convert('RGB'),(1024,1024),method=Image.Resampling.LANCZOS,color='white')
prompt=make_prompt(row['character'],row['script'],'conservative')
timers={};calls={}
def wrap(obj,name,label):
 original=getattr(obj,name)
 def measured(*args,**kwargs):
  torch.cuda.synchronize();t=time.perf_counter()
  result=original(*args,**kwargs)
  torch.cuda.synchronize();timers[label]=timers.get(label,0)+time.perf_counter()-t;calls[label]=calls.get(label,0)+1
  return result
 setattr(obj,name,measured)
wrap(pipe,'encode_prompt','prompt_encoding')
wrap(pipe.vae,'encode','vae_encoding')
wrap(pipe.vae,'decode','vae_decoding')
wrap(pipe.transformer,'forward','transformer_forward')
print('READY',flush=True)
records=[]
for batch,steps,label in [(1,4,'warmup'),(1,40,'batch1'),(2,40,'batch2')]:
 timers.clear();calls.clear();torch.cuda.reset_peak_memory_stats()
 gens=[torch.Generator('cuda').manual_seed(s) for s in [90,20261116][:batch]]
 torch.cuda.synchronize();start=time.perf_counter()
 with torch.inference_mode():
  result=pipe(image=[image],prompt=prompt,negative_prompt=' ',true_cfg_scale=4.,num_inference_steps=steps,height=1024,width=1024,num_images_per_prompt=batch,generator=gens).images
 torch.cuda.synchronize();total=time.perf_counter()-start
 record=dict(label=label,batch=batch,steps=steps,images=len(result),total_seconds=total,seconds_per_image=total/batch,phases=dict(timers),calls=dict(calls),allocated_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
 records.append(record);(root/'speed_benchmark.json').write_text(json.dumps(records,indent=2));print(json.dumps(record),flush=True)