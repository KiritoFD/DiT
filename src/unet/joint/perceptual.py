"""Route B (2026-11-16 Klein post-training): perceptual FM on real GT.

The FM target distribution is untouched (real GT latents from the base run). A small
image branch reconstructs the denoised latent with a one-step Euler prediction
(``zhat = z_t - t * v_theta``) at low/mid noise (t in [t_min, t_max]), decodes it
through the frozen SD-VAE, and adds two terms:

* ``L_ink``    vs the Klein edit: blurred gradient-magnitude L1 (soft, no
  pixel-coincident edge requirement) + per-image ink tone moments (mean/std).
* ``L_structure`` vs the original GT: pooled low-frequency L1 + ink-mass gap.

The branch's gradient share is calibrated against the FM gradient every
``calibrate_every`` steps (PairBudget-style snapshot method, no autograd.grad): on a
calibration step the FM grads already in ``.grad`` are snapshotted, zeroed, the
perceptual loss is backpropagated at weight 1, the resulting norm sets
``weight = gradient_ratio * fm_norm / perc_norm``, the FM grads are restored and the
weighted perceptual grads are added on top. Non-calibration steps backpropagate
``weight * loss`` directly.

Interface mirrors ``JointDecoderObjective`` so ``runtime/train.py`` can drive both.
"""
import numpy as np
import torch
from torch.nn import functional as F
from .objective import frozen_fingerprint


def _total_norm(vecs):
    return torch.norm(torch.stack([v.float().norm() for v in vecs]))


class PairedTargets:
    """manifest.csv reader: columns img_id,gt_path,klein_path (repo-relative)."""
    def __init__(self,manifest):
        import csv
        self.rows={}
        with open(manifest,encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                self.rows[int(r['img_id'])]=(r['gt_path'],r['klein_path'])
        if not self.rows:raise ValueError('empty manifest: '+str(manifest))
    def __call__(self,ids):
        from PIL import Image
        gt=[];kl=[]
        for value in ids:
            g,k=self.rows[int(value)]
            a=Image.open(g).convert('RGB');b=Image.open(k).convert('RGB')
            if a.size!=(256,256) or b.size!=(256,256):
                raise ValueError(f'paired target not 256x256 for img_id {value}')
            gt.append(torch.from_numpy(np.asarray(a,copy=True)).permute(2,0,1).float()/127.5-1)
            kl.append(torch.from_numpy(np.asarray(b,copy=True)).permute(2,0,1).float()/127.5-1)
        return torch.stack(gt).cuda(non_blocking=True),torch.stack(kl).cuda(non_blocking=True)


class PerceptualObjective:
    def __init__(self,config,block):
        from diffusers import AutoencoderKL
        from tools.klein_posttrain.imgops import luma01,grad_mag,gauss_blur
        self._imgops=(luma01,grad_mag,gauss_blur)
        self.sf=config.vae_scaling_factor;self.shift=config.vae_shift_factor
        self.seed=config.seed
        self.count=int(block.get('image_batch',16));self.micro=int(block.get('image_micro',8))
        self.t_min=float(block.get('t_min',.2));self.t_max=float(block.get('t_max',.5))
        self.ink_weight=float(block.get('ink_weight',1.))
        self.structure_weight=float(block.get('structure_weight',.5))
        self.target_ratio=float(block.get('gradient_ratio',.10))
        self.every=int(block.get('calibrate_every',500))
        self.vae=AutoencoderKL.from_pretrained(config.vae_path,local_files_only=True).cuda().eval().requires_grad_(False)
        assert not any(getattr(m,'gradient_checkpointing',False) for m in self.vae.modules())
        self.frozen_sha=frozen_fingerprint(self.vae)
        self.weight=None;self.state=None;self.checked=False

    def decode(self,z):
        return self.vae.decode(z.float()/self.sf+self.shift).sample

    def _ink_terms(self,pred,klein):
        luma01,grad_mag,gauss_blur=self._imgops
        lp=luma01(pred);lk=luma01(klein)
        # soft gradient matching: blur tolerates small spatial offsets -- the point is
        # stroke sharpness/edge-energy statistics, not coincident edges (GAR lesson).
        g1=gauss_blur(grad_mag(lp),2.)-gauss_blur(grad_mag(lk),2.)
        g2=gauss_blur(grad_mag(F.avg_pool2d(lp,4)),1.)-gauss_blur(grad_mag(F.avg_pool2d(lk,4)),1.)
        grad_l1=g1.abs().mean()+g2.abs().mean()
        ip=1.-lp;ik=1.-lk
        tone=F.l1_loss(ip.mean((1,2,3)),ik.mean((1,2,3)))+ \
             F.l1_loss(ip.flatten(1).std(1),ik.flatten(1).std(1))
        return grad_l1+tone,grad_l1,tone

    def _structure_terms(self,pred,gt):
        luma01,_,_=self._imgops
        lp=luma01(pred);lg=luma01(gt)
        low=F.l1_loss(F.avg_pool2d(lp,4),F.avg_pool2d(lg,4))+ \
            F.l1_loss(F.avg_pool2d(lp,8),F.avg_pool2d(lg,8))
        mass=F.l1_loss((1.-lp).mean((1,2,3)),(1.-lg).mean((1,2,3)))
        return low+mass,low,mass

    def backward(self,model,z,g,conditions,global_step,targets=None,img_ids=None,reader=None):
        luma01,_,_=self._imgops
        n=min(self.count,len(z));rng=np.random.default_rng(self.seed+global_step*100003)
        ids=torch.tensor(rng.choice(len(z),n,replace=False),device=z.device)
        if reader is None or img_ids is None:
            raise ValueError('perceptual branch needs the paired manifest reader')
        gt,klein=reader([img_ids[i] for i in ids.cpu().tolist()])
        if not self.checked:
            # One-time pairing contract: the FM batch carries GT latents, so
            # encode(GT).mode must reproduce them and decode(z) must reproduce the
            # GT image (same guard as JointDecoderObjective). Klein side is checked
            # by an ink-mass sanity window; its latent round-trip is validated in P0.
            with torch.no_grad():
                mean=(self.vae.encode(gt[:2]).latent_dist.mode()-self.shift)*self.sf
                latent_error=float((mean-z[ids[:2]]).abs().mean())
                rec_error=float((self.decode(z[ids[:2]])-gt[:2]).abs().mean())
                kmass=float((1.-luma01(klein)).mean())
            if latent_error>.15 or rec_error>.10:
                raise ValueError(f'GT/latent crop or VAE mismatch: latent={latent_error}, '
                                 f'reconstruction={rec_error}')
            if not .02<=kmass<=.8:
                raise ValueError(f'Klein targets look wrong (mean ink mass {kmass:.3f})')
            self.checked=True
        w,s=conditions
        raw=getattr(model,'_orig_mod',model)
        trainable=[p for p in raw.parameters() if p.requires_grad]
        calibrate=self.weight is None or global_step%self.every==0
        fm_snapshot=None
        if calibrate:
            # Snapshot FM grads (step() already backpropagated them), clear, measure
            # the perceptual branch alone, then restore and add weight-scaled grads.
            fm_snapshot=[p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                         for p in trainable]
            fm_norm=float(_total_norm(fm_snapshot))
            for p in trainable:p.grad=None
        stats=dict(perceptual_samples=n,calibrated=bool(calibrate))
        with torch.random.fork_rng(devices=[z.device.index or 0]):
            torch.manual_seed(self.seed+global_step*100003+7)
            tt=torch.rand(n,device=z.device)*(self.t_max-self.t_min)+self.t_min
            eps=torch.randn_like(z[ids])
            for begin in range(0,n,self.micro):
                part=slice(begin,begin+self.micro);selected=ids[part];frac=len(selected)/n
                t=tt[part]
                zt=z[selected]*(1-t[:,None,None,None])+eps[part]*t[:,None,None,None]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    velocity=model(zt,t*1000.,w[selected],g=g[selected],
                                   y_script=s[selected],condition_dropped=True)
                zhat=zt-t[:,None,None,None]*velocity.float()
                pred=self.decode(zhat)
                ink,grad_l1,tone=self._ink_terms(pred,klein[part])
                struct,low,mass=self._structure_terms(pred,gt[part])
                loss=self.ink_weight*ink+self.structure_weight*struct
                (frac*loss if calibrate else self.weight*frac*loss).backward()
                if begin==0:
                    stats.update(ink=float(ink.detach()),grad=float(grad_l1.detach()),
                                 tone=float(tone.detach()),low=float(low.detach()),
                                 mass=float(mass.detach()))
                del pred,loss,zhat,velocity
        if calibrate:
            perc_vecs=[p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
                       for p in trainable]
            perc_norm=float(_total_norm(perc_vecs))
            weight=self.target_ratio*fm_norm/max(perc_norm,1e-12)
            weight=float(min(max(weight,0.),10.))
            for p,snap in zip(trainable,fm_snapshot):p.grad=snap
            for p,pg in zip(trainable,perc_vecs):p.grad.add_(pg,alpha=weight)
            self.weight=weight
            self.state=dict(weight=weight,ratio=self.target_ratio,fm_norm=fm_norm,
                            perc_norm=perc_norm,step=int(global_step))
            stats.update(weight=weight,fm_norm=fm_norm,perc_norm=perc_norm)
        else:
            stats.update(weight=self.weight)
        return stats

    def clip_decoder(self):
        return 0.

    def update_ema(self):
        return None

    def checkpoint(self):
        assert frozen_fingerprint(self.vae)==self.frozen_sha,'Frozen latent coordinates changed'
        return dict(perceptual=dict(state=self.state,weight=self.weight,
                    vae_frozen_sha256=self.frozen_sha,scaling=self.sf,shift=self.shift,
                    image_batch=self.count,image_micro=self.micro))

    def restore(self,ck):
        pk=ck['perceptual']
        assert pk['vae_frozen_sha256']==self.frozen_sha
        assert pk['scaling']==self.sf and pk['shift']==self.shift
        self.weight=float(pk['weight']);self.state=pk['state']
