"""Resumable, sequential GPU1 S1/S2/H1/H2 experiment, 18h wall budget."""
import argparse
import math
import time
from pathlib import Path
import numpy as np
import torch
from src.unet.io import load,diffusion
from .data import ROOT,BASE,SF,SHIFT,Data,prepare,save_json,load_vae
from .model import WriterModel,verify_isolation
from .metrics import image_losses
from .evaluate import milestone,baselines

STAGES=[('S1',3,3000,False,False,None),('S2',3,2500,False,True,'S1'),
        ('H1',6,3000,False,False,None),('H2',6,4000,True,False,'H1')]


def atomic_torch(path,value):
    tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)


def grad_norm(loss,params):
    grads=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return torch.stack([g.detach().float().square().sum() for g in grads if g is not None]).sum().sqrt()


def stage_run(spec,data,args,deadline):
    name,writer,steps,content,aux,parent=spec
    out=ROOT/'runs'/name;out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return
    torch.manual_seed(90+writer);np.random.seed(90+writer)
    base,cfg,_=load(str(BASE),'cuda');model=WriterModel(base,writer,content).cuda()
    cfg.vae_path='pretrained_models/sd-vae-ft-ema'
    params=[p for p in model.parameters() if p.requires_grad]
    if parent:
        ck=torch.load(ROOT/'runs'/parent/'latest.pt',map_location='cpu',weights_only=False)
        assert ck['step']==ck['steps']
        model.load_adapter(ck['ema'])
    check=verify_isolation(model)
    if parent is None:assert check['initial_all_equal'], 'zero initialization differs from original'
    save_json(out/'initial_isolation.json',check)
    opt=torch.optim.AdamW(params,lr=3e-5,weight_decay=.02)
    ema={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
    start=0;scale_w=scale_f=0.;prior_seconds=0.
    if (out/'latest.pt').exists():
        ck=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
        assert ck['writer']==writer and ck['content']==content and ck['steps']==steps
        model.load_adapter(ck['adapter']);opt.load_state_dict(ck['optimizer'])
        ema={k:v.cuda() for k,v in ck['ema'].items()};start=ck['step']
        scale_w,scale_f=ck['scales'];prior_seconds=ck.get('stage_seconds',0.)
        torch.set_rng_state(ck['rng_cpu']);torch.cuda.set_rng_state(ck['rng_cuda'])
        np.random.set_state(ck['rng_numpy'])
    process=diffusion(cfg);vae=load_vae() if aux else None
    ids=data.split[str(writer)]['train'];begin=time.monotonic()
    model.train();log=open(out/'train.jsonl','a',buffering=1)
    print(f'{name}: writer={writer} train={len(ids)} steps={start}/{steps} trainable={sum(p.numel() for p in params)} batch={args.batch} micro={args.micro}',flush=True)
    def checkpoint(step):
        pack=dict(stage=name,writer=writer,content=content,step=step,steps=steps,base=str(BASE),
                  adapter=model.adapter_state(),ema={k:v.detach().cpu() for k,v in ema.items()},
                  optimizer=opt.state_dict(),scales=(scale_w,scale_f),rng_cpu=torch.get_rng_state(),
                  rng_cuda=torch.cuda.get_rng_state(),rng_numpy=np.random.get_state(),
                  stage_seconds=prior_seconds+time.monotonic()-begin)
        atomic_torch(out/'latest.pt',pack)
        if step%1000==0 or step==steps:
            atomic_torch(out/f'adapter_{step:05d}.pt',{k:v for k,v in pack.items() if k!='optimizer'})
    for step in range(start+1,steps+1):
        if time.monotonic()>deadline:
            checkpoint(step-1)
            save_json(ROOT/'status.json',dict(state='budget_reached',stage=name,step=step-1,
                      resumable=True,reason='18h wall-clock ceiling including preparation and evaluation'))
            raise SystemExit(3)
        lr=3e-5*min(step/100.,1.)*(.1+.9*.5*(1+math.cos(math.pi*max(step-100,0)/max(steps-100,1))))
        for group in opt.param_groups:group['lr']=lr
        chosen=np.random.choice(ids,args.batch,replace=True)
        opt.zero_grad(set_to_none=True);fm_total=0.;details={}
        for offset in range(0,args.batch,args.micro):
            batch=chosen[offset:offset+args.micro]
            z,g,w,s,_=data.batch(batch,strong=writer==6)
            t=process.sample_t(len(z),'cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=process.training_losses(model,z,t,dict(y_callig=w,y_script=s,g=g))['loss'].mean()
            (loss*len(z)/args.batch).backward()
            fm_total+=float(loss.detach())*len(z)/args.batch
        if aux:
            # Separate low-noise auxiliary draw leaves logit-normal FM unchanged.
            z,g,w,s,x=data.batch(chosen[:8],images=True)
            t=torch.rand(len(z),device='cuda')*.3+.2;noise=torch.randn_like(z)
            zt=(1-t[:,None,None,None])*z+t[:,None,None,None]*noise
            with torch.autocast('cuda',dtype=torch.bfloat16):
                velocity=model(zt,t*1000,w,g=g,y_script=s,condition_dropped=True).float()
            z0=zt-t[:,None,None,None]*velocity
            # FP16 decoder backward underflows for spatially averaged image losses.
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=vae.decode(z0/SF+SHIFT).sample
            width,freq=image_losses(pred,x)
            # Each update measures both losses against the accumulated FM gradient.
            main_norm=torch.stack([p.grad.detach().float().square().sum() for p in params if p.grad is not None]).sum().sqrt()
            nw=grad_norm(width,params);nf=grad_norm(freq,params)
            if nw<=0 or nf<=0:raise RuntimeError('auxiliary gradient vanished')
            scale_w=float((.04*main_norm/nw.clamp_min(1e-12)).clamp(max=100))
            scale_f=float((.04*main_norm/nf.clamp_min(1e-12)).clamp(max=100))
            (scale_w*width+scale_f*freq).backward()
            details=dict(width=float(width),frequency=float(freq),lambda_width=scale_w,lambda_frequency=scale_f,
                         aux_gradient_upper_fraction=float((scale_w*nw+scale_f*nf)/main_norm.clamp_min(1e-12)))
        norm=torch.nn.utils.clip_grad_norm_(params,1.)
        if not torch.isfinite(norm):raise RuntimeError(f'{name} nonfinite gradient at {step}')
        opt.step()
        decay=min(.999,(1+step)/(10+step))
        with torch.no_grad():
            for key,p in model.named_parameters():
                if key in ema:ema[key].lerp_(p.detach(),1-decay)
        if step%25==0 or step==1:
            elapsed=prior_seconds+time.monotonic()-begin
            record=dict(stage=name,step=step,steps=steps,fm=fm_total,lr=lr,grad=float(norm),
                        seconds_per_step=elapsed/step,eta_seconds=elapsed/step*(steps-step),
                        memory_gib=torch.cuda.max_memory_allocated()/2**30,**details)
            log.write(__import__('json').dumps(record)+'\n');save_json(ROOT/'status.json',dict(state='training',**record))
            print(record,flush=True)
        if step%250==0:checkpoint(step)
        if step%1000==0 or step==steps:
            checkpoint(step)
            raw=model.adapter_state();model.load_adapter(ema);model.eval()
            # Release decoder during standard eval, which loads its own frozen copy.
            if vae is not None:del vae;vae=None;torch.cuda.empty_cache()
            milestone(model,cfg,data,writer,name,step,full=step==steps)
            model.load_adapter(raw);model.train()
            if aux:vae=load_vae()
    save_json(out/'complete.json',dict(stage=name,step=steps,seconds=prior_seconds+time.monotonic()-begin,
              checkpoint=str(out/'latest.pt')))
    log.close();del model,base,opt,ema,vae;torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=int,default=256)
    p.add_argument('--micro',type=int,default=128);p.add_argument('--hours',type=float,default=18)
    p.add_argument('--check-only',action='store_true');args=p.parse_args()
    torch.set_num_threads(8);torch.backends.cudnn.benchmark=False
    started=time.monotonic();prepare();data=Data()
    if args.check_only:
        base,_,_=load(str(BASE),'cuda')
        for writer in (3,6):
            model=WriterModel(base,writer,writer==6).cuda()
            print(verify_isolation(model),flush=True)
        return
    save_json(ROOT/'plan.json',dict(stages=STAGES,base=str(BASE),gpu=1,peak_lr=3e-5,warmup=100,
              batch=args.batch,micro=args.micro,hours=args.hours,song_std='off, fixed sigma .65',
              huaisu_std='strong, tiers .20/.25/.40/.15 at base clock30k',
              real_gt='original S4 binary GT, threshold128; no Klein',
              auxiliary='8 images, t=.2-.5, gradient norm upper bound8% of FM per update'))
    baselines(data)
    for spec in STAGES:stage_run(spec,data,args,started+args.hours*3600)
    save_json(ROOT/'status.json',dict(state='complete',seconds=time.monotonic()-started))


if __name__=='__main__':main()
