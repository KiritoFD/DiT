"""Small same-input ablation; select a measured configuration, preserving image semantics."""
import csv
import gc
import json
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worker import create_pipe, seed, save, compile_transformer
from performance.io_pipeline import load_batch

ROOT = Path('/root/Workspace/DiT_clean_v5_20261128')
OUT = ROOT/'setup/performance'


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    rows = list(csv.DictReader((ROOT/'input/train.csv').open(encoding='utf-8-sig')))
    groups = defaultdict(list)
    for row in rows:
        groups[row['calligrapher']].append(row)
    selected = [r for start in (0,2) for values in groups.values() for r in values[start:start+2]]
    assert len(selected)==32
    _, images = load_batch(selected)
    cache=torch.load(ROOT/'input/conditioning/uniform_prompt_embeds.pt',map_location='cpu',weights_only=True)
    embeds=cache['prompt_embeds'].cuda()
    pipe=create_pipe(ROOT,True,'none')
    compile_only='--compile-only' in sys.argv
    records, reference = [], []
    if compile_only:
        from PIL import Image
        records=json.loads((OUT/'results.json').read_text())
        reference=[np.asarray(Image.open(OUT/'samples/baseline_b8_slicing'/f'{i:02d}.png')).astype(np.float32) for i in range(16)]

    def call(batch, offset=0):
        return pipe(image=images[offset:offset+batch],prompt_embeds=embeds.repeat(batch,1,1),
            height=512,width=512,num_inference_steps=4,guidance_scale=1.,max_sequence_length=512,
            generator=[torch.Generator('cuda').manual_seed(seed(r)) for r in selected[offset:offset+batch]]).images

    def case(name,batch,slicing,compiled=False):
        nonlocal reference
        print('BEGIN',name,flush=True)
        save(OUT/'status.json',dict(phase=name,started=time.time()))
        record=dict(name=name,batch=batch,vae_slicing=slicing,compile_mode='regional' if compiled else 'none')
        began=time.monotonic()
        try:
            pipe.vae.enable_slicing() if slicing else pipe.vae.disable_slicing()
            if compiled:
                compile_transformer(pipe)
                signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Compile warmup exceeded 240s')))
                signal.alarm(240)
            warm=call(batch)
            del warm
            torch.cuda.synchronize()
            signal.alarm(0)
            record['warmup_seconds']=time.monotonic()-began
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            began=time.monotonic()
            outputs=[]
            for offset in range(0,32,batch):outputs.extend(call(batch,offset))
            torch.cuda.synchronize()
            seconds=time.monotonic()-began
            arrays=[np.asarray(im).astype(np.float32) for im in outputs]
            if not reference:reference=arrays
            mae=float(np.mean([np.abs(a-b).mean()/255 for a,b in zip(arrays,reference)]))
            agreement=float(np.mean([((a.mean(2)<128)==(b.mean(2)<128)).mean() for a,b in zip(arrays,reference)]))
            record.update(seconds=seconds,images_per_second=32/seconds,
                peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                mean_pixel_absolute_error=mae,ink_mask_agreement=agreement,
                status='ok' if mae<.02 and agreement>=.97 else 'output_difference_rejected')
            target=OUT/'samples'/name
            target.mkdir(parents=True,exist_ok=True)
            for i,im in enumerate(outputs[:16]):im.save(target/f'{i:02d}.png')
            del outputs,arrays
        except Exception as error:
            signal.alarm(0)
            record.update(status='failed',error=type(error).__name__+':'+str(error)[:1200])
        records.append(record)
        save(OUT/'results.json',records)
        print(json.dumps(record),flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        return record

    if not compile_only:
        case('baseline_b8_slicing',8,True)
        case('b8_batched_vae',8,False)
        r=case('b16_batched_vae',16,False)
        if r.get('status')=='ok' and r['peak_allocated_GiB']<16:
            case('b32_batched_vae',32,False)
    best=max((r for r in records if r['status']=='ok'),key=lambda r:r['images_per_second'])
    case(('regional_shared_compile_b' if compile_only else 'regional_compile_b')+str(best['batch']),best['batch'],best['vae_slicing'],True)
    best=max((r for r in records if r['status']=='ok'),key=lambda r:r['images_per_second'])
    save(OUT/'selected.json',{k:best[k] for k in ['batch','vae_slicing','compile_mode']})
    save(OUT/'status.json',dict(phase='complete',selected=best,finished=time.time()))
    print('SELECTED',json.dumps(best),flush=True)


if __name__=='__main__':main()
