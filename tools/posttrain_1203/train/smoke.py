"""Real 3090 batch: unchanged FM parity, weighted gradients, full-state update."""
import csv
import fcntl
import itertools
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from src.train.ckpt import capture_rng, restore_rng
from src.train.ema import update_ema
from src.unet.io import diffusion
from src.utils.std_soft_glyph import StdSoftGlyphStore
from tools.flux_full_v7.train import WeightedEpochSampler
from tools.posttrain_1203.foreground import _occupancy
from tools.style_matrix.runtime.common import construct, optimizer, step


def main():
    root=Path('/root/Workspace/DiT');os.chdir(root)
    base=root/'assets/flux-full';out=base/'posttrain_1203'
    lock=(base/'pipeline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert '3090' in torch.cuda.get_device_name(0)
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    parent=base/'runs/S4_top8_flux_full_100k/checkpoints/0100000.pt'
    ck=torch.load(parent,map_location='cpu',weights_only=False)
    spec=json.loads((base/'continue_100k.json').read_text())
    raw,cfg,_=construct(spec,initialize_source=False)
    raw.load_state_dict(ck['delta'],strict=True)
    opt=optimizer(raw,cfg)
    topology=[(g['name'],len(g['params'])) for g in opt.param_groups]
    assert topology==[(g['name'],len(g['params'])) for g in ck['opt']['param_groups']]
    opt.load_state_dict(ck['opt'])
    rows=list(csv.DictReader(Path(cfg.data_csv).open(encoding='utf-8-sig')))
    sampler=WeightedEpochSampler(rows,cfg.batch,cfg.seed);sampler.set_epoch(100)
    selected=[rows[i] for i in itertools.islice(iter(sampler),cfg.batch)]
    wanted={int(r['img_id']) for r in selected};latents={}
    for path in sorted(Path(cfg.latent_shards_dir).glob('shard_*.npz')):
        with np.load(path,allow_pickle=False) as shard:
            hits=[(i,int(v)) for i,v in enumerate(shard['img_ids']) if int(v) in wanted]
            if not hits:continue
            data=shard['latents'];names=shard['names']
            by_id={int(r['img_id']):r for r in selected}
            for i,iid in hits:
                assert str(names[i])==Path(by_id[iid]['image_path']).name
                latents[iid]=data[i].astype(np.float32)
    assert set(latents)==wanted
    z=torch.from_numpy(np.stack([latents[int(r['img_id'])] for r in selected])).cuda().to(memory_format=torch.channels_last)
    store=StdSoftGlyphStore(cfg.std_soft_root,is_train=False,eval_sigma=cfg.std_soft_eval_sigma,preload=False)
    glyph=torch.stack([store.get(int(r['script_id']),r['character']) for r in selected]).cuda()
    wm={int(k):int(v) for k,v in json.loads(Path(cfg.callig_remap_json).read_text()).items()}
    sm={int(k):int(v) for k,v in json.loads(Path(cfg.font_remap_json).read_text()).items()}
    writer=torch.tensor([wm[int(r['calligrapher_id'])] for r in selected],device='cuda')
    script=torch.tensor([sm[int(r['script_id'])] for r in selected],device='cuda')
    with ThreadPoolExecutor(max_workers=12) as pool:
        ink=np.stack(list(pool.map(_occupancy,[r['image_path'] for r in selected])))
    weights=1+2*torch.from_numpy(ink).cuda().float()[:,None]/255
    weights=weights/weights.mean((1,2,3),keepdim=True)
    ones=torch.ones_like(weights)
    process=diffusion(cfg);raw.train();model=torch.compile(raw,mode='default')
    assert restore_rng(ck['rng']);rng=capture_rng()
    started=time.monotonic()
    loss=step(model,process,z,glyph,writer,script,cfg.microbatch,spatial_weights=None)
    plain=loss.clone();grads=[p.grad.clone() for p in raw.parameters() if p.grad is not None]
    opt.zero_grad(set_to_none=True);assert restore_rng(rng)
    loss=step(model,process,z,glyph,writer,script,cfg.microbatch,spatial_weights=ones)
    current=[p.grad for p in raw.parameters() if p.grad is not None]
    error=torch.stack([(a-b).abs().max() for a,b in zip(grads,current)]).max()
    assert torch.allclose(loss,plain,rtol=1e-6,atol=1e-7)
    assert float(error)<1e-6
    del grads,current
    opt.zero_grad(set_to_none=True);assert restore_rng(rng)
    weighted=step(model,process,z,glyph,writer,script,cfg.microbatch,spatial_weights=weights)
    norm=torch.nn.utils.clip_grad_norm_([p for p in raw.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
    assert bool(torch.isfinite(weighted))
    opt.step();opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    report=dict(device=torch.cuda.get_device_name(0),batch=cfg.batch,microbatch=cfg.microbatch,
                compiled=cfg.compile,plain_fm=float(plain),ones_fm=float(loss),
                exact_ones_gradient_max_error=float(error),weighted_fm=float(weighted),
                weighted_grad_norm=float(norm),weight_mean=float(weights.mean()),
                weight_range=[float(weights.min()),float(weights.max())],
                seconds=time.monotonic()-started,peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                source_step=ck['train_steps'],status='passed_real_batch_backward_and_optimizer',
                training_effect='smoke only; no quality result')
    (out/'smoke.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
