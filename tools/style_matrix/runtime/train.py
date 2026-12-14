"""Plain FM matrix runner, reusing repository data, STD bank, FM, EMA and ckpt."""
import argparse
import copy
import itertools
import json
import logging
import os
from pathlib import Path
import signal
import time
import torch
from torch.utils.data import DataLoader,Sampler
from src.unet.io import Config,training_args,diffusion
from src.unet.data import loader,StdBank
from src.train.step import build_cosine_scheduler,build_restart_scheduler
from src.train.ema import update_ema
from src.train.ckpt import build_checkpoint,WRITER,restore_rng,capture_rng,drain_ckpt
from src.unet.style.diagnostics import inspect,gradient_report
from .common import (construct,optimizer,synthetic,step,save,seed,sha,condition_report,
    disable_sites,assert_sites_disabled)


class OffsetSampler(Sampler):
    def __init__(self,base,epoch,skip):self.base=base;self.epoch=epoch;self.skip=skip
    def __iter__(self):
        self.base.set_epoch(self.epoch)
        return itertools.islice(iter(self.base),self.skip,None)
    def __len__(self):return len(self.base)-self.skip


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--stop',required=True,type=int)
    p.add_argument('--resume',default='');p.add_argument('--run',required=True)
    a=p.parse_args();spec=json.loads(Path(a.spec).read_text());cfg=Config(**spec['config'])
    if getattr(cfg,'study_spec',''):raise ValueError('S/J runtime does not mix legacy study adapters')
    requested_stop=a.stop
    run=Path(a.run);run.mkdir(parents=True,exist_ok=True)
    if not spec.get('schedule_restart') and not 0<a.stop<=cfg.lr_decay_steps:
        raise ValueError('Stop outside fixed LR horizon')
    if (run/'identity.json').exists() and json.loads((run/'identity.json').read_text()) not in (
            spec['identity'],spec.get('continues_identity')):
        raise ValueError('Run directory belongs to another experiment')
    if not a.resume and any((run/'checkpoints').glob('*.pt')):
        raise FileExistsError('Existing checkpoint: resume explicitly, never restart over it')
    existing=sorted((run/'checkpoints').glob('*.pt.done'))
    if existing and (not a.resume or Path(a.resume).resolve()!=existing[-1].with_suffix('').resolve()):
        raise FileExistsError('Resume must use the newest published checkpoint in this arm')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s');log=logging.getLogger('matrix')
    torch.set_num_threads(8);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    raw,cfg,transfer=construct(spec,initialize_source=not bool(a.resume))
    if spec.get('config',{}).get('train_scope')=='writer_table_only':
        keep=('style_representation.table.','style_representation.project.')
        frozen=0
        for n,p in raw.named_parameters():
            if not any(n.startswith(k) for k in keep) and p.requires_grad:
                p.requires_grad_(False);frozen+=1
        print(f'[train_scope] writer_table_only: frozen {frozen} params',flush=True)
    # 2026-11-01 [D1]: decoder-only post-training keeps the whole generator frozen.
    # Skipping FM as well means no wasted forward/backward on the U-Net.
    freeze_backbone=bool(spec.get('freeze_backbone',False))
    skip_fm=bool(spec.get('skip_fm',False))
    # 2026-11-02 [P0->S4]: S4-W must freeze the U-Net *content* path but still TRAIN the
    # style branch (R2 + I1 + writer rows). Plain `freeze_backbone` is all-or-nothing --
    # it froze the injection parameters too, leaving no tensor with grad, and backward
    # died with "element 0 of tensors does not require grad". `train_scope` names the
    # prefixes that stay trainable when the backbone is frozen.
    scope=spec.get('train_scope') or ()
    if isinstance(scope,str):scope=(scope,)
    if freeze_backbone:
        keep_prefixes=tuple(scope) if scope else ('style_representation.','style_injections.',
                                                  'backbone.writer.')
        frozen=0
        for n,p in raw.named_parameters():
            if p.requires_grad and not any(n.startswith(k) for k in keep_prefixes):
                p.requires_grad_(False);frozen+=1
        trainable=[n for n,p in raw.named_parameters() if p.requires_grad]
        print(f'[train_scope] freeze_backbone: frozen {frozen} generator tensors; '
              f'trainable {len(trainable)} ({keep_prefixes}); '
              f'skip_fm={skip_fm}',flush=True)
        if not trainable:
            raise ValueError('freeze_backbone left no trainable parameters -- check '
                             'train_scope against the actual parameter names')
        # FM is skipped only when nothing can learn from it (decoder-only arms). With a
        # trainable style branch the forward pass must run so the gradient reaches it;
        # `skip_fm=True` there would silently train nothing at all.
        if skip_fm:
            raise ValueError(f'skip_fm=True but {len(trainable)} params are trainable; '
                             f'the style branch needs the FM forward to receive gradient')
    # The generator is genuinely being trained if any of its parameters still need grad.
    # EMA and milestone sampling must key on this, not on `freeze_backbone`: that flag is
    # a request, and S4-W freezes only part of the generator while still training the
    # style branch. Keying on the flag would leave EMA stuck at P0 for all of S4-W.
    generator_trains=any(p.requires_grad for p in raw.parameters())
    resume=torch.load(a.resume,map_location='cpu',weights_only=False) if a.resume else None
    start=int(resume['train_steps']) if resume else 0
    if resume:
        source_identity=resume.get('study_identity',resume['matrix_identity'])
        if resume['matrix_identity'] not in (spec['continues_identity'],spec['identity']) or source_identity not in (spec['continues_identity'],spec['identity']):
            raise ValueError('Resume checkpoint identity does not match this arm parent or continuation')
        assert start<requested_stop, 'Resume already reached the requested study boundary'
        schedule=spec.get('schedule_restart')
        if schedule and start==schedule['origin']:
            marker=json.loads(Path(a.resume).with_suffix('.pt.done').read_text())
            if marker['sha256']!=spec['identity']['resume_checkpoint_sha256']:
                raise ValueError('Resume checkpoint marker differs from sealed parent identity')
        elif resume['matrix_identity']!=spec['identity']:
            raise ValueError('Only this arm can resume beyond its pinned parent checkpoint')
        raw.load_state_dict(resume['delta'],strict=True)
    else:
        # `inspect(calibrate=True)` rescales every injection gain so that
        # delta_rms/base_rms == 0.1. That is right for a freshly initialised style
        # branch, but a post-training arm that inherited its gains from the source
        # checkpoint would have them overwritten -- e.g. K's 14.81/24.27/37.06 came
        # back as 6.01/19.87/22.52, silently perturbing a "frozen" generator.
        # `calibrate_gains: false` keeps the inherited values.
        calibrate_gains=bool(spec.get('calibrate_gains',True))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            initial=condition_report(raw,cfg,calibrate=calibrate_gains)
        if not calibrate_gains:print('[sites] gain calibration skipped (inherited)',flush=True)
        save(run/'initialization.json',dict(transfer=transfer,diagnostics=initial))
    # 2026-11-01 [F arms]: silence the injection sites the diagnosis proved harmful.
    # Zeroing gain is exact (delta*gain) and free; freezing drops the site params
    # out of `optimizer()` so lr_style_inj only ever reaches the surviving site.
    disabled_sites=[int(i) for i in spec.get('disable_injection_sites',[])]
    if disabled_sites:
        print(f'[sites] disabled on raw {disable_sites(raw,disabled_sites)}',flush=True)
    auxiliary=None;reader=None;writer_auxiliary=None
    if spec.get('kind')=='joint':
        import csv
        jc=spec['joint']
        if jc['arm']=='EG':
            from src.unet.joint.eg_style import EGStyleObjective
            auxiliary=EGStyleObjective(cfg,jc['refs_npz'],every=jc.get('every',4),
                image_micro=jc.get('image_micro',4),target_ratio=jc.get('target_ratio',0.02))
        else:
            from src.unet.joint.objective import JointDecoderObjective,GTImages
            cal=json.loads(Path(jc['calibration']).read_text())
            assert cal['source_checkpoint_sha256']==sha(spec['source'])
            assert cal['train_csv_sha256']==sha(cfg.data_csv), 'Calibration used a different training set'
            auxiliary=JointDecoderObjective(jc['arm'],cfg,image_micro=jc['image_micro'],image_batch=jc['image_batch'],
                img_weight=cal['image_weight'],rec_weight=cal['reconstruction_weight'])
            assert cal['vae_frozen_sha256']==auxiliary.frozen_sha
            reader=GTImages(list(csv.DictReader(open(cfg.data_csv,encoding='utf-8-sig'))))
        if resume:auxiliary.restore(resume)
    elif spec.get('perceptual'):
        # 2026-11-17 [Klein pt-B]: FM stays on real GT; an image branch adds the
        # Klein ink/structure terms with a calibrated gradient share. The base
        # checkpoint predates this arm, so its state is absent there by design.
        from src.unet.joint.perceptual import PairedTargets,PerceptualObjective
        pc=spec['perceptual']
        auxiliary=PerceptualObjective(cfg,pc);reader=PairedTargets(pc['manifest'])
        if resume and 'perceptual' in resume:auxiliary.restore(resume)
    if spec.get('writer_style'):
        from src.unet.joint.writer_style import WriterStyleObjective
        writer_auxiliary=WriterStyleObjective(cfg,spec['writer_style'])
        if resume:writer_auxiliary.restore(resume)
    ema=copy.deepcopy(raw).eval().requires_grad_(False)
    if resume:
        ema.load_state_dict(resume['ema'],strict=True)
    opt=optimizer(raw,cfg,auxiliary.vae.decoder if auxiliary else None,scratch=spec.get('initialization')=='scratch')
    if spec.get('decoder_lr'):
        hit=[g for g in opt.param_groups if g.get('name')=='decoder']
        if not hit:raise ValueError('decoder_lr set but no decoder group exists (needs a joint arm)')
        for g in hit:g['lr']=float(spec['decoder_lr'])
        print(f'[decoder] lr overridden to {spec["decoder_lr"]}',flush=True)
    config_lrs=spec.get('restart_base_lrs',[g['lr'] for g in opt.param_groups])
    restart=spec.get('schedule_restart')
    if restart and not resume:raise ValueError('Controlled LR restart requires --resume')
    if resume:
        if disabled_sites:
            print(f'[sites] disabled on ema {disable_sites(ema,disabled_sites,freeze=False)}',flush=True)
        opt.load_state_dict(resume['opt'])
    if restart:
        origin=restart.get('origin',start)
        scheduler=build_restart_scheduler(opt,start_step=origin,horizon=restart['horizon'],
            warmup_steps=restart['warmup'],peak_scale=restart['peak_scale'],min_lr_ratio=cfg.min_lr_ratio)
        scheduler.last_epoch=start
        scheduler.base_lrs=config_lrs
        for group,lr in zip(opt.param_groups,config_lrs):
            group['initial_lr']=lr
        if start>origin:
            if resume['matrix_identity']!=spec['identity']:
                raise ValueError('Restart continuation checkpoint identity mismatch')
            scheduler.load_state_dict(resume['scheduler'])
        previous_lrs=resume['scheduler'].get('_last_lr',resume['scheduler'].get('last_lr'))
        if previous_lrs is None:
            raise KeyError('Checkpoint scheduler state has neither _last_lr nor last_lr')
        if len(previous_lrs)!=len(opt.param_groups):
            raise ValueError('Parent scheduler groups do not match optimizer topology')
        current_lrs=([float(lr) for lr in previous_lrs]
                     if start==origin else scheduler.get_last_lr())
        for group,lr in zip(opt.param_groups,current_lrs):group['lr']=float(lr)
    else:
        scheduler=build_cosine_scheduler(opt,warmup_steps=cfg.warmup,total_steps=cfg.lr_decay_steps,min_lr_ratio=cfg.min_lr_ratio)
        if resume:
            scheduler.load_state_dict(resume['scheduler']);assert scheduler.last_epoch==start
    args=training_args(cfg,run)
    args.ema_decay=float(spec.get('ema_decay',cfg.ema_decay))
    args.ema_interval=int(spec.get('ema_interval',cfg.ema_interval))
    args.ema_warmup=bool(spec.get('ema_warmup',cfg.ema_warmup))
    args.ema_start_step=int(spec.get('ema_start_step',cfg.ema_start_step))
    args.in_mem_eval=False
    if resume:
        args.epoch_steps=int(spec.get('sampler_epoch_steps',resume['rng_meta']['epoch_steps']))
        args.ckpt_every=args.epoch_steps
    args.matrix_identity=spec['identity']
    dataset,sampler,_,_,_=loader(cfg,args,log,start)
    sampler_epoch_origin=int(spec.get('sampler_epoch_origin',0))
    if len(sampler)!=args.epoch_steps*cfg.batch:
        raise ValueError('Sampler length and runtime epoch length differ')
    pair_weight=float(spec.get('velocity_pair_weight',0.))
    pair_start = spec['identity'].get('pair_start_step', 0)
    if pair_weight:
        import csv
        from tools.style_matrix.velocity_pair import PairBudget
        pair_budget=PairBudget(resume.get('velocity_pair_calibration') if resume else None,
                               target=spec.get('velocity_pair_gradient_ratio',.25),
                               interval=spec['identity'].get('pair_calibration_interval',500))
        pair_rows={int(r['img_id']):r for r in csv.DictReader(open(cfg.data_csv,encoding='utf-8-sig'))}
    bank=StdBank(cfg);process=diffusion(cfg)
    save(run/'resolved_config.json',spec['config']);save(run/'identity.json',spec['identity'])
    if resume:
        if not restore_rng(resume['rng'],log):
            raise ValueError('Full-state resume requires complete RNG state')
    else:seed(cfg.seed+10000)
    forward=torch.compile(raw,mode='default') if cfg.compile else raw
    log.info('Training initialization=%s compile=%s batch=%s microbatch=%s; no gradient checkpointing',
             spec.get('initialization','source'),cfg.compile,cfg.batch,cfg.microbatch or cfg.batch)
    raw.train();metrics=open(run/'train.jsonl','a',buffering=1)
    stop_requested=False
    def request_stop(*_):
        nonlocal stop_requested
        stop_requested=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    begun=time.monotonic();checkpoint=None;step_number=start
    milestones=set(spec['milestones'])|{requested_stop}
    trainable=[p for p in raw.parameters() if p.requires_grad]
    while step_number<requested_stop and not stop_requested:
        epoch=(step_number-sampler_epoch_origin)//args.epoch_steps
        offset=((step_number-sampler_epoch_origin)%args.epoch_steps)*cfg.batch
        gen=torch.Generator().manual_seed(int(spec.get('sampler_seed',cfg.seed))+epoch)
        batches=DataLoader(dataset,batch_size=cfg.batch,sampler=OffsetSampler(sampler,epoch,offset),
            num_workers=cfg.workers,pin_memory=True,drop_last=True,generator=gen,**({'prefetch_factor':4} if cfg.workers else {}))
        for batch in batches:
            if step_number>=requested_stop or stop_requested:break
            z=batch['latent'].cuda(non_blocking=True).float().to(memory_format=torch.channels_last)
            clean=batch['std_soft'].cuda(non_blocking=True).float()
            if batch['std_soft'].dtype==torch.uint8:clean=clean/255.
            if clean.ndim==3:clean=clean[:,None]
            g=bank(batch,'cuda',step_number,clean=clean)
            w=batch['y_callig_raw'].cuda(non_blocking=True);s=batch['y_script'].cuda(non_blocking=True)
            spatial_weights=(batch['fm_spatial_weights'].cuda(non_blocking=True)
                             if 'fm_spatial_weights' in batch else None)
            opt.zero_grad(set_to_none=True)
            if auxiliary:
                loss,conditions=step(forward,process,z,g,w,s,cfg.microbatch or cfg.batch,
                    return_conditions=True,fm=not skip_fm)
                aux_stats=auxiliary.backward(forward,z,g,conditions,step_number,
                    img_ids=batch['img_id'].tolist(),reader=reader)
                decoder_norm=auxiliary.clip_decoder()
            else:loss=step(forward,process,z,g,w,s,cfg.microbatch or cfg.batch,
                           spatial_weights=spatial_weights)
            pair_loss=None
            if pair_weight and step_number >= pair_start:
                pair_loss=pair_budget.backward(forward,z,g,w,s,batch,pair_rows,cfg.pair_fraction,
                                               cfg.microbatch or cfg.batch,step_number)
            writer_stats=(writer_auxiliary.backward(forward,z,g,(w,s),step_number)
                          if writer_auxiliary else None)
            norm=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True) \
                if trainable else torch.zeros((),device=z.device)
            opt.step();scheduler.step();step_number+=1
            if generator_trains:update_ema(ema,raw,.999)
            if auxiliary:auxiliary.update_ema()
            if step_number%10==0 or step_number==1:
                # CUDA launches are async: without a sync the elapsed time only
                # measures kernel launch, which under-reports step time by orders
                # of magnitude on short runs.
                torch.cuda.synchronize()
                rec=dict(step=step_number,fm=None if loss is None else float(loss),
                    grad_norm=float(norm),clipped=float(norm)>1,
                    steps_per_s=(step_number-start)/(time.monotonic()-begun),lr=scheduler.get_last_lr(),
                    peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                    peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
                if auxiliary:rec.update(auxiliary=aux_stats,decoder_grad_norm=decoder_norm)
                if pair_loss is not None:
                    rec.update(velocity_pair=float(pair_loss),pair_calibration=pair_budget.state)
                if writer_stats is not None:rec['writer_style']=writer_stats
                if spatial_weights is not None:
                    rec['spatial_weight_mean']=float(spatial_weights.mean())
                metrics.write(json.dumps(rec)+'\n');print(json.dumps(rec),flush=True)
            if (step_number in milestones or step_number in (100,500)) and generator_trains:
                rng=capture_rng()
                if os.environ.get('DSH_GRAD_DEBUG'):
                    print('[grad-debug] step',step_number,'fm',None if loss is None else float(loss),
                          {p:[(n,None if q.grad is None else float(q.grad.abs().max()))
                             for n,q in raw.named_parameters() if n.startswith(p)][:3]
                           for p in ('style_representation','style_injections','backbone')},flush=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    diagnostics=condition_report(raw,cfg)
                if cfg.style_matrix_repr>=0:diagnostics['gradient']=gradient_report(raw)
                save(run/'diagnostics'/f'{step_number:07d}.json',diagnostics)
                assert restore_rng(rng)
            if step_number in milestones or step_number%args.ckpt_every==0:
                if disabled_sites:
                    assert_sites_disabled(raw,disabled_sites);assert_sites_disabled(ema,disabled_sites)
                ck=build_checkpoint(raw,opt,ema,scheduler,args,step_number,log)
                if disabled_sites:ck['disabled_injection_sites']=disabled_sites
                if pair_weight:ck['velocity_pair_calibration']=pair_budget.state
                ck['matrix_identity']=spec['identity'];ck['rng_meta']['resume_kind']='deterministic_pair_sampler_offset'
                ck['study_identity']=spec['identity']
                if auxiliary:ck.update(auxiliary.checkpoint())
                if writer_auxiliary:ck.update(writer_auxiliary.checkpoint())
                checkpoint=run/'checkpoints'/f'{step_number:07d}.pt'
                checkpoint.parent.mkdir(exist_ok=True)
                WRITER.submit(ck,str(checkpoint))
        del batches
    if checkpoint is None or checkpoint.stem!=f'{step_number:07d}':
        checkpoint=run/'checkpoints'/f'{step_number:07d}.pt';checkpoint.parent.mkdir(exist_ok=True)
        if disabled_sites:
            assert_sites_disabled(raw,disabled_sites);assert_sites_disabled(ema,disabled_sites)
        ck=build_checkpoint(raw,opt,ema,scheduler,args,step_number,log);ck['matrix_identity']=spec['identity'];ck['study_identity']=spec['identity']
        if disabled_sites:ck['disabled_injection_sites']=disabled_sites
        if pair_weight:ck['velocity_pair_calibration']=pair_budget.state
        if auxiliary:ck.update(auxiliary.checkpoint())
        if writer_auxiliary:ck.update(writer_auxiliary.checkpoint())
        WRITER.submit(ck,str(checkpoint))
    drain_ckpt(log,strict=True)
    save(run/'completion.json',dict(step=step_number,requested=requested_stop,stopped=stop_requested,
        checkpoint=str(checkpoint),checkpoint_sha256=json.loads(checkpoint.with_suffix('.pt.done').read_text())['sha256'],
        seconds=time.monotonic()-begun))
    metrics.close()
    if stop_requested:raise SystemExit(75)


if __name__=='__main__':main()
