"""All-eight-writer test200 inference in spare VRAM, CPU SSIM scoring."""
from collections import Counter
import csv
from datetime import datetime,timezone
import gc
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from src.unet.io import load,diffusion
from tools.writer_specialist.data import BANK,TOP,SF,SHIFT,load_vae,save_json,read_csv
from tools.writer_specialist.evaluate import load_model as load_adapter_model
from .score_ssim import gray,ssim

ROOT=Path('assets/flux_writer20k_20261117')
OUT=ROOT/'all8_test200_20261121'
BASE_RUN=TOP/'runs/S4_binary_scratch/checkpoints'
OLD=Path('assets/writer_specialist_binary_20261117')
BATCH=8


def arms():
    result=[('base20k',BASE_RUN/'0020000.pt','native'),('base30k',BASE_RUN/'0030000.pt','native')]
    for writer in (3,6):
        for step in (250,500,750,1000):
            result.append((f'flux_w{writer}_{step:04d}',ROOT/f'runs/writer{writer}/checkpoint_{step:04d}.pt','native'))
    result.append(('old_pt_B',TOP/'runs/pt_B/checkpoints/0035000.pt','native'))
    for stage,step in [('S1',3000),('S2',2500),('H1',3000),('H2',3000)]:
        result.append((f'old_{stage}_{step:04d}',OLD/f'runs/{stage}/adapter_{step:05d}.pt','adapter'))
    return result


@torch.inference_mode()
def infer(name,path,kind,rows,glyph,lookup):
    folder=OUT/'samples'/name;folder.mkdir(parents=True,exist_ok=True)
    if all((folder/(r['img_id']+'.png')).exists() for r in rows):return
    free,total=torch.cuda.mem_get_info()
    if free<3*2**30:raise RuntimeError(f'Less than3GiB spare VRAM: {free/2**30:.2f}')
    if kind=='native':
        model,cfg,checkpoint=load(str(path),'cuda',use_ema=True)
        del checkpoint
    else:model,cfg=load_adapter_model(path)
    assert abs(cfg.vae_scaling_factor-SF)<1e-12 and abs(cfg.vae_shift_factor-SHIFT)<1e-12
    model.eval().to(memory_format=torch.channels_last)
    process=diffusion(cfg,evaluation=True);vae=load_vae()
    began=time.monotonic();generated=0
    for start in range(0,len(rows),BATCH):
        rs=rows[start:start+BATCH]
        if all((folder/(r['img_id']+'.png')).exists() for r in rs):continue
        g=torch.from_numpy(np.stack([glyph[lookup[int(r['script_id']),r['character']]] for r in rs])).cuda().float()/255
        w=torch.tensor([int(r['calligrapher_id']) for r in rs],device='cuda')
        s=torch.tensor([{0:0,3:1,8:2}[int(r['script_id'])] for r in rs],device='cuda')
        noise=torch.cat([torch.randn((1,4,32,32),device='cuda',
                  generator=torch.Generator(device='cuda').manual_seed(90+int(r['img_id']))) for r in rs])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=process.ddim_sample_loop(model.forward_with_cfg,noise.shape,x_T=noise,
                model_kwargs=dict(y_callig=w,y_script=s,g=g,cfg_scale=1.),device='cuda')
        decoded=[]
        for zz in z.split(4):
            with torch.autocast('cuda',dtype=torch.float16):decoded.append(vae.decode(zz.float()/SF+SHIFT).sample.float())
        px=((torch.cat(decoded).clamp(-1,1)+1)*127.5).byte().cpu().permute(0,2,3,1).numpy()
        for r,x in zip(rs,px):
            dest=folder/(r['img_id']+'.png');temp=dest.with_suffix('.tmp.png')
            Image.fromarray(x).save(temp);temp.replace(dest)
        generated+=len(rs)
        if (start+len(rs))%40==0 or start+len(rs)==len(rows):
            state=dict(state='inference',variant=name,n=start+len(rs),total=len(rows),
                       seconds=time.monotonic()-began,seconds_per_image=(time.monotonic()-began)/generated,
                       allocated_gib=torch.cuda.max_memory_allocated()/2**30)
            save_json(OUT/'status.json',state);print(json.dumps(state),flush=True)
    del model,vae,process,z,decoded;gc.collect();torch.cuda.empty_cache()


def score(name,path,rows,gt):
    folder=OUT/'samples'/name;records=[]
    for row in rows:
        identity=row['img_id'];a,b=ssim(gt[identity],gray(folder/(identity+'.png')))
        records.append(dict(variant=name,img_id=identity,writer=int(row['calligrapher_id']),
                            character=row['character'],ssim=a,ssim_valid=b))
    grouped={str(w):dict(n=len(sub:=[r for r in records if r['writer']==w]),
                        ssim=float(np.mean([r['ssim'] for r in sub])),
                        ssim_valid=float(np.mean([r['ssim_valid'] for r in sub]))) for w in range(8)}
    result=dict(variant=name,checkpoint=str(path),n=len(records),writers=8,
                ssim=float(np.mean([r['ssim'] for r in records])),
                ssim_macro8=float(np.mean([r['ssim'] for r in grouped.values()])),
                ssim_valid=float(np.mean([r['ssim_valid'] for r in records])),by_writer=grouped)
    save_json(OUT/'metrics'/f'{name}.json',dict(summary=result,per_image=records))
    return result,records


def report(summaries,records,protocol):
    save_json(OUT/'results.json',dict(protocol=protocol,summary=summaries))
    for filename,items in [('summary.csv',[{k:v for k,v in r.items() if k!='by_writer'} for r in summaries]),('per_image.csv',records)]:
        if items:
            with open(OUT/filename,'w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)
    lines=['# 全8书家 test200 SSIM','',
           '所有checkpoint重新以相同采样协议生成完整200张图，覆盖8位书家。评分仅CPU。',
           '原GT阈值128；预测不二值化。主列沿用项目Gaussian11/sigma1.5全图SSIM；另存去边界SSIM。','',
           '|Checkpoint|n|整体SSIM|8书家等权SSIM|去边界SSIM|','|---|---:|---:|---:|---:|']
    for r in summaries:lines.append(f"|{r['variant']}|{r['n']}|{r['ssim']:.6f}|{r['ssim_macro8']:.6f}|{r['ssim_valid']:.6f}|")
    lines+=['','## 分书家','', '|Checkpoint|'+'|'.join(f'Writer{i}' for i in range(8))+'|', '|---|'+'---:|'*8]
    for r in summaries:lines.append('|'+r['variant']+'|'+'|'.join(f"{r['by_writer'][str(i)]['ssim']:.6f}" for i in range(8))+'|')
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    # Hard allocator cap around4.8GiB on the48GiB card. Never touch GPU0.
    torch.cuda.set_per_process_memory_fraction(.10)
    rows=read_csv(TOP/'eval/eval_test200.csv')
    counts=Counter(int(r['calligrapher_id']) for r in rows)
    assert len(rows)==200 and len({r['img_id'] for r in rows})==200 and set(counts)==set(range(8))
    variants=arms()
    assert all(p.is_file() for _,p,_ in variants),[(n,str(p)) for n,p,_ in variants if not p.is_file()]
    keys=json.loads((BANK/'glyph_keys.json').read_text());lookup={(int(s),c):i for i,(s,c) in enumerate(keys)}
    glyph=np.load(BANK/'eval_glyph.npy',mmap_mode='r')
    gt={r['img_id']:(gray(r['image_path'])>=128/255.).astype(np.float64) for r in rows}
    protocol=dict(n=200,writer_counts=dict(counts),weights='EMA',noise='seed90+img_id',
                  sampling='Heun50/NFE100/CFG1, BF16 UNet, FP16 original S4 decoder',
                  batch=BATCH,memory_format='channels_last, identical for all variants',
                  ssim='CPU float64; gray256; original binary GT; Gaussian11/sigma1.5/population covariance',
                  gpu=1,allocator_fraction=.10,created_utc=datetime.now(timezone.utc).isoformat())
    save_json(OUT/'protocol.json',protocol);print(json.dumps(protocol),flush=True)
    summaries=[];all_records=[];began=time.monotonic()
    for name,path,kind in variants:
        print(f'BEGIN {name} {path}',flush=True)
        infer(name,path,kind,rows,glyph,lookup)
        result,records=score(name,path,rows,gt)
        summaries.append(result);all_records.extend(records)
        report(summaries,all_records,protocol)
        print('SCORED '+json.dumps(result),flush=True)
    save_json(OUT/'status.json',dict(state='complete',variants=len(summaries),images=len(all_records),seconds=time.monotonic()-began))
    note=f'\nAll8 SSIM complete: {OUT}/REPORT.md; {len(summaries)} checkpoints x200 images, 8 writers, freshly matched sampling; GPU1 allocator capped10%, CPU SSIM.\n'
    for p in ['training.md','ckpts.md','1027.md','Data.md','Disk.md']:
        with open(p,'a',encoding='utf-8') as f:f.write(note)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        save_json(OUT/'status.json',dict(state='failed',error=repr(error)))
        raise
