"""Original S4 FM, independent strict-EMA20k forks on FLUX-only targets."""
import copy
from dataclasses import asdict, replace
import gc
import json
import math
from pathlib import Path
import random
import signal
import time
import numpy as np
import torch
from PIL import Image
from src.unet.io import load, diffusion
from src.train.ema import update_ema
from tools.style_matrix.runtime.common import step as fm_step
from tools.writer_specialist.data import BANK, read_csv, save_json, load_vae
from tools.writer_specialist.evaluate import render, poster
from tools.writer_specialist.metrics import morphology
from tools.klein_posttrain.imgops import ssim_pair

ROOT=Path('assets/flux_writer20k_20261117')
SOURCE=Path('assets/new8_20261115/runs/S4_binary_scratch/checkpoints/0020000.pt')
ORIGIN=20000
STEPS=1000


def atomic_save(path,value):
    temp=path.with_suffix('.tmp')
    torch.save(value,temp);temp.replace(path)


class Data:
    def __init__(self,writer):
        self.writer=writer
        self.rows=read_csv(ROOT/f'writer{writer}_train.csv')
        self.valid=read_csv(ROOT/f'writer{writer}_valid.csv')
        z=np.load(ROOT/f'latents_writer{writer}/shard_00000.npz',allow_pickle=True)
        ids=list(map(int,z['img_ids']))
        assert len(ids)==len(set(ids))==len(self.rows)
        order={i:k for k,i in enumerate(ids)}
        assert set(ids)=={int(r['img_id']) for r in self.rows}
        assert all(int(r['calligrapher_id'])==writer and
                   r['image_path'].startswith('assets/klein_quality256_capacity/train256/')
                   and Path(r['image_path']).is_file() for r in self.rows)
        assert not {r['character'] for r in self.rows}&{r['character'] for r in self.valid}
        self.z=torch.from_numpy(z['latents'][[order[int(r['img_id'])] for r in self.rows]]).cuda().float()
        keys=json.loads((BANK/'glyph_keys.json').read_text())
        lookup={(int(s),c):i for i,(s,c) in enumerate(keys)}
        glyph=np.load(BANK/'eval_glyph.npy',mmap_mode='r')
        self.g=torch.from_numpy(np.stack([glyph[lookup[int(r['script_id']),r['character']]]
                                         for r in self.rows])).cuda().float()/255
        self.s=torch.tensor([{0:0,3:1,8:2}[int(r['script_id'])] for r in self.rows],device='cuda')

    def batch(self,n=256):
        ix=torch.randint(len(self.rows),(n,),device='cuda')
        return self.z[ix].to(memory_format=torch.channels_last),self.g[ix],torch.full((n,),self.writer,device='cuda'),self.s[ix]


def rng_state():
    return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                numpy=np.random.get_state(),python=random.getstate())


def restore_rng(state):
    torch.set_rng_state(state['torch']);torch.cuda.set_rng_state(state['cuda'])
    np.random.set_state(state['numpy']);random.setstate(state['python'])


@torch.no_grad()
def evaluate(model,cfg,data,update):
    directory=ROOT/'eval'/f'writer{data.writer}'/f'{update:04d}'
    directory.mkdir(parents=True,exist_ok=True)
    state=rng_state();model.eval();vae=load_vae()
    summary=render(model,cfg,data.valid,directory/'heldout',vae)
    # Evaluate against held-out FLUX targets only when they genuinely exist.
    paired=json.loads((ROOT/f'writer{data.writer}_paired.json').read_text())
    stats=[]
    for item in paired:
        identity=item['gt']['img_id']
        target=np.asarray(Image.open(item['flux']['image_path']).convert('L'),dtype=np.float32)/255
        pred=np.asarray(Image.open(directory/'heldout'/f'{identity}.png').convert('L'),dtype=np.float32)/255
        metric=morphology(target,pred)
        metric['ssim']=float(ssim_pair(torch.from_numpy(target)[None,None],torch.from_numpy(pred)[None,None]))
        stats.append(dict(img_id=identity,**metric))
    save_json(directory/'flux_metrics.json',stats)
    save_json(directory/'flux_summary.json',dict(n=len(stats),**{
        k:np.mean([r[k] for r in stats],axis=0).tolist() for k in stats[0] if k!='img_id'}))
    baseline=ROOT/'eval'/f'writer{data.writer}'/'0000/heldout'
    if update:
        poster(data.valid[:20],[('base20k',baseline),(f'FLUX-FT +{update}',directory/'heldout')],directory/'poster20.png')
        rs=[p['gt'] for p in paired[:6]]
        poster(rs,[('FLUX target',Path('assets/klein_quality256_capacity/train256')),
                   ('base20k',baseline),(f'FLUX-FT +{update}',directory/'heldout')],directory/'paired.png')
    save_json(directory/'protocol.json',dict(update=update,source=str(SOURCE),ema=True,
             steps=50,sampler='heun',cfg=1,noise='seed90+img_id',gt_reference='original binary',
             flux_reference='actual held-out FLUX target; no substitute'))
    del vae;gc.collect();torch.cuda.empty_cache();restore_rng(state)
    return summary


def run(writer):
    out=ROOT/'runs'/f'writer{writer}';out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return
    torch.manual_seed(90);np.random.seed(90);random.seed(90)
    raw,cfg,source=load(str(SOURCE),'cuda',use_ema=True)
    assert source['train_steps']==ORIGIN
    cfg=replace(cfg,output=str(out),data_csv=str(ROOT/f'writer{writer}_train.csv'),
                latent_shards_dir=str(ROOT/f'latents_writer{writer}'),batch=256,microbatch=128,
                lr=1e-5,warmup=100,pair_fraction=0.,std_shape_aug='off',std_shape_cache='',
                vae_path='pretrained_models/sd-vae-ft-ema',ckpt_every=250,eval_every=250,
                eval_csv=str(ROOT/f'writer{writer}_valid.csv'))
    # Preserve the strict source EMA and all inherited I1 gains. No calibration.
    raw=raw.to(memory_format=torch.channels_last)
    ema=copy.deepcopy(raw).eval().requires_grad_(False)
    del source
    parameters=[p for p in raw.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(parameters,lr=1e-5,weight_decay=.02,fused=True)
    data=Data(writer);process=diffusion(cfg);start=0;prior=0.
    latest=out/'latest.pt'
    if latest.exists():
        saved=torch.load(latest,map_location='cpu',weights_only=False)
        assert saved['source']==str(SOURCE) and saved['writer']==writer
        raw.load_state_dict(saved['delta'],strict=True);ema.load_state_dict(saved['ema'],strict=True)
        opt.load_state_dict(saved['opt']);restore_rng(saved['rng'])
        start=saved['update'];prior=saved['seconds'];del saved
    save_json(out/'config.json',dict(config=asdict(cfg),source=str(SOURCE),writer=writer,
              initialization='strict base20k EMA, fresh optimizer and source-initialized EMA',
              trainable_parameters=sum(p.numel() for p in parameters),additional_adapters=False))
    if not (ROOT/'eval'/f'writer{writer}'/'0000/heldout/summary.json').exists():evaluate(ema,cfg,data,0)
    raw.train();begun=time.monotonic();eval_seconds=0.;stopping=False;completed=start
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    def checkpoint(update):
        pack=dict(architecture=cfg.architecture,config=asdict(cfg),train_steps=ORIGIN+update,
                  source=str(SOURCE),writer=writer,update=update,
                  delta={k:v.detach().cpu() for k,v in raw.state_dict().items()},
                  ema={k:v.detach().cpu() for k,v in ema.state_dict().items()},
                  opt=opt.state_dict(),rng=rng_state(),seconds=prior+time.monotonic()-begun)
        path=out/f'checkpoint_{update:04d}.pt';atomic_save(path,pack)
        # Point latest at the completed boundary without a second multi-GB write.
        link=out/'latest.tmp'
        if link.exists():link.unlink()
        link.symlink_to(path.name);link.replace(latest)
        return path
    log=open(out/'train.jsonl','a',buffering=1)
    print(f'[start] writer={writer} update={start}/{STEPS} n={len(data.rows)} base20k EMA; pure FM, full original S4',flush=True)
    for update in range(start+1,STEPS+1):
        lr=1e-5*min(update/100.,1.)*(.1+.9*.5*(1+math.cos(math.pi*max(update-100,0)/900)))
        for group in opt.param_groups:group['lr']=lr
        z,g,w,s=data.batch();opt.zero_grad(set_to_none=True)
        loss=fm_step(raw,process,z,g,w,s,128)
        norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        opt.step();update_ema(ema,raw,.999);completed=update
        if update%10==0 or update==1:
            torch.cuda.synchronize();elapsed=time.monotonic()-begun-eval_seconds
            sec=elapsed/(update-start)
            record=dict(state='training',writer=writer,update=update,updates=STEPS,
                        global_step=ORIGIN+update,fm=float(loss),grad=float(norm),lr=lr,
                        seconds_per_step=sec,eta_training_seconds=sec*(STEPS-update),
                        allocated_gib=torch.cuda.max_memory_allocated()/2**30)
            log.write(json.dumps(record)+'\n');save_json(ROOT/'status.json',record);print(record,flush=True)
        if update%250==0 or stopping:
            checkpoint(update)
            if stopping:break
            timer=time.monotonic();evaluate(ema,cfg,data,update);eval_seconds+=time.monotonic()-timer
            raw.train()
    log.close()
    if stopping:
        save_json(ROOT/'status.json',dict(state='stopped',writer=writer,update=completed,resumable=True))
        raise SystemExit(75)
    save_json(out/'complete.json',dict(writer=writer,update=completed,checkpoint=str(latest),
              seconds=prior+time.monotonic()-begun,eval_seconds=eval_seconds))
    note=f'\nFLUX20k writer{writer} completed +{completed}, checkpoint {latest}; eval {ROOT}/eval/writer{writer}/1000. Full original S4 FM, FLUX-only target.\n'
    for p in ['training.md','ckpts.md','1027.md','Data.md','Disk.md']:
        with open(p,'a',encoding='utf-8') as f:f.write(note)


def main():
    torch.set_num_threads(8);torch.backends.cudnn.benchmark=True
    for writer in (3,6):
        run(writer);gc.collect();torch.cuda.empty_cache()
    save_json(ROOT/'status.json',dict(state='complete',writers=[3,6],updates_each=STEPS))


if __name__=='__main__':
    try:main()
    except SystemExit:raise
    except BaseException as error:
        save_json(ROOT/'status.json',dict(state='failed',error=repr(error)))
        raise
