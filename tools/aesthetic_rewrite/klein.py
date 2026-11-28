"""Frozen GT/prompt Klein4B generation, first calls report pure inference timing."""
import json,time
from pathlib import Path
from datetime import datetime,timezone
import torch
from PIL import Image,ImageOps
from diffusers import Flux2KleinPipeline
root=Path('assets/aesthetic_klein4b_20261116')
jobs=json.loads((root/'jobs.json').read_text())
for folder in ('native1024','train256','metadata'):(root/folder).mkdir(exist_ok=True)
model='/model/ModelScope/black-forest-labs/FLUX.2-klein-4B'
torch.set_num_threads(4)
print('LOADING',model,flush=True);t=time.perf_counter()
pipe=Flux2KleinPipeline.from_pretrained(model,torch_dtype=torch.bfloat16,local_files_only=True).to('cuda')
pipe.set_progress_bar_config(disable=True);pipe.vae.enable_tiling()
print('LOAD_SECONDS',time.perf_counter()-t,flush=True)
completed=len(list((root/'metadata').glob('*.json')));timings=[]
for job in jobs:
 stem=f"{job['img_id']}_{job['strength']}_90"
 meta=root/'metadata'/f'{stem}.json'
 if meta.exists():continue
 image=ImageOps.pad(Image.open(job['input_path']).convert('RGB'),(1024,1024),method=Image.Resampling.LANCZOS,color='white')
 torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
 with torch.inference_mode():
  result=pipe(image=image,prompt=job['prompt'],height=1024,width=1024,num_inference_steps=4,guidance_scale=1.,generator=torch.Generator('cuda').manual_seed(90)).images[0]
 torch.cuda.synchronize();inference=time.perf_counter()-start
 start=time.perf_counter();result.save(root/'native1024'/f'{stem}.png');result.resize((256,256),Image.Resampling.LANCZOS).save(root/'train256'/f'{stem}.png');save_seconds=time.perf_counter()-start
 timings.append(inference);completed+=1
 record=dict(job,model=model,steps=4,guidance_scale=1.,status='candidate',inference_seconds=inference,save_seconds=save_seconds,peak_GiB=torch.cuda.max_memory_allocated()/2**30,created_utc=datetime.now(timezone.utc).isoformat())
 meta.write_text(json.dumps(record,ensure_ascii=False,indent=2))
 stable=timings[1:] if len(timings)>1 else timings
 progress=dict(completed=completed,target=len(jobs),last_inference_seconds=inference,steady_seconds_per_image=sum(stable[-10:])/len(stable[-10:]),save_seconds=save_seconds,peak_GiB=record['peak_GiB'])
 progress['remaining_hours']=(len(jobs)-completed)*progress['steady_seconds_per_image']/3600
 (root/'progress.json').write_text(json.dumps(progress,indent=2));print(json.dumps(progress),flush=True)
(root/'DONE.json').write_text(json.dumps(dict(completed=completed,status='candidates_ready_for_review')))