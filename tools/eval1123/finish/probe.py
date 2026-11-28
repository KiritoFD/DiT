"""CUDA ArcFace probe with a 75% raw held-character admission gate."""
import argparse
from collections import defaultdict
from pathlib import Path
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from tools.eval1123.run import rows, write_csv, write_json
from .patch_data import OUT


class ArcProbe(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.backbone=convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        first=self.backbone.features[0][0]
        gray=nn.Conv2d(1,first.out_channels,4,stride=4)
        with torch.no_grad():
            gray.weight.copy_(first.weight.sum(dim=1,keepdim=True))
            gray.bias.copy_(first.bias)
        self.backbone.features[0][0]=gray
        self.backbone.classifier[-1]=nn.Identity()
        self.backbone.features[:4].requires_grad_(False)
        self.class_weights=nn.Parameter(torch.randn(8,768)*.02)

    def forward(self,x):
        features=self.backbone((x-.45)/.225).float()
        return F.normalize(features) @ F.normalize(self.class_weights.float()).T


def randomize(x):
    n=len(x)
    rand=lambda:torch.rand(n,1,1,1,device=x.device)
    x=((x-.5)*(.75+.5*rand())+.5+(.16*rand()-.08)).clamp(0,1).pow(.75+.5*rand())
    # Four randomized Gaussian strengths per batch; replicated padding preserves edges.
    parts=[]
    axis=torch.arange(-4,5,device=x.device)
    for part in x.chunk(4):
        sigma=(1.2*torch.rand((),device=x.device)).clamp_min(.07)
        k=(-axis.square()/(2*sigma.square())).exp()
        k=k/k.sum()
        parts.append(F.conv2d(F.pad(part,(4,4,4,4),mode="replicate"),(k[:,None]*k[None,:])[None,None]))
    x=torch.cat(parts)
    mode=rand()
    threshold=.35+.30*rand()
    x=torch.where(mode<.15,(x>=threshold).float(),x)
    x=torch.where((mode>=.15)&(mode<.30),x+.018*torch.randn_like(x),x)
    theta=(torch.rand(n,device=x.device)*2-1)*math.radians(5)
    co,si=theta.cos(),theta.sin()
    z=torch.zeros_like(co)
    mat=torch.stack((co,-si,z,si,co,z),1).reshape(n,2,3)
    grid=F.affine_grid(mat,x.shape,align_corners=False)
    return (1-F.grid_sample(1-x,grid,align_corners=False)).clamp(0,1)


def arc_loss(cos,labels):
    c=cos.float().clamp(-.99999,.99999)
    true=c[torch.arange(len(c),device=c.device),labels]
    transformed=true*math.cos(.3)-(1-true.square()).sqrt()*math.sin(.3)
    transformed=torch.where(true>math.cos(math.pi-.3),transformed,true-math.sin(math.pi-.3)*.3)
    result=c.scatter(1,labels[:,None],transformed[:,None])
    return F.cross_entropy(result*16,labels,label_smoothing=.05)


def to_gpu(x):
    return torch.as_tensor(np.asarray(x)).to(device="cuda",dtype=torch.float32,non_blocking=True)[:,None]/255


@torch.inference_mode()
def image_scores(model,bank,indices,counts,batch,view=0):
    model.eval()
    parts=[]
    # Load complete image bags for validation and apply the same per-image mean.
    for start in range(0,len(indices),max(1,batch//16)):
        ids=indices[start:start+max(1,batch//16)]
        x=to_gpu(bank[ids,view].reshape(-1,64,64))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            pred=(model(x)*16).reshape(len(ids),16,8).float()
        keep=torch.arange(16,device="cuda")[None,:]<torch.as_tensor(counts[ids,view],device="cuda")[:,None]
        parts.append(((pred*keep[:,:,None]).sum(1)/keep.sum(1)[:,None]).cpu().numpy())
    return np.concatenate(parts)


def analyze(logits,rs,allowed):
    records=[]
    for raw,row in zip(logits,rs,strict=True):
        w,s=int(row["writer_id"]),int(row["script_id"])
        candidates=allowed[s]
        assert w in candidates
        other=[j for j in candidates if j!=w]
        wrong=max(other,key=lambda j:raw[j]) if other else None
        records.append(dict(img_id=int(row["img_id"]),character=row["character"],writer_id=w,script_id=s,
                            pred8=int(raw.argmax()),pred_same=int(max(candidates,key=lambda j:raw[j])),
                            margin=float(raw[w]-raw[wrong]) if wrong is not None else None))
    return records


def save_metrics(rs,path):
    write_csv(path,rs)
    result=dict(n=len(rs),accuracy=float(np.mean([r["writer_id"]==r["pred8"] for r in rs])),
                same_script_accuracy=float(np.mean([r["writer_id"]==r["pred_same"] for r in rs])),
                by_script={})
    conf=[]
    for s in sorted({r["script_id"] for r in rs}):
        q=[r for r in rs if r["script_id"]==s]
        cm=np.zeros((8,8),dtype=int)
        for r in q:cm[r["writer_id"],r["pred_same"]]+=1
        result["by_script"][s]=dict(n=len(q),accuracy=float(np.trace(cm)/len(q)),confusion=cm.tolist())
        conf.extend(dict(script_id=s,actual=w,predicted=j,n=int(cm[w,j])) for w in range(8) for j in range(8))
    write_csv(path.with_name(path.stem+"_confusion.csv"),conf)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--patches-per-view",type=int,default=2)
    p.add_argument("--bag",type=int,default=1)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--initialize",type=Path)
    p.add_argument("--unfreeze",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    assert a.batch%a.bag==0
    torch.manual_seed(1123)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.cuda.set_per_process_memory_fraction(.41)
    bank=np.load(OUT/"patches.npy",mmap_mode="r")
    panel=rows(OUT/"panel.csv")
    train=[r for r in panel if r["split"]=="train"]
    val=[r for r in panel if r["split"]=="val"]
    assert not ({r["character"] for r in train}&{r["character"] for r in val})
    writer=np.full(len(bank),-1,dtype=np.int64)
    counts=np.zeros((len(bank),2),np.int64)
    allowed=defaultdict(set)
    for r in panel:
        i=int(r["index"])
        writer[i]=int(r["writer_id"])
        counts[i]=int(r["n_raw"]),int(r["n_flux"])
        if r["split"]=="train":
            allowed[int(r["script_id"])].add(writer[i])
    train_ids=np.array([int(r["index"]) for r in train])
    val_ids=np.array([int(r["index"]) for r in val])
    model=ArcProbe(pretrained=a.initialize is None)
    if a.initialize is not None:
        model.load_state_dict(torch.load(a.initialize,map_location="cpu",weights_only=True),strict=True)
    if a.unfreeze:
        model.backbone.features.requires_grad_(True)
    model=model.cuda().to(memory_format=torch.channels_last)
    params=[q for q in model.parameters() if q.requires_grad]
    opt=torch.optim.AdamW(params,lr=3e-4,weight_decay=.02,fused=True)
    rng=np.random.default_rng(1123)
    best=-1
    history=[]
    began=time.monotonic()
    # Train on both domains for each ID. Draw a fresh FPS patch subset each epoch.
    ids=np.repeat(train_ids,2*a.patches_per_view)
    domains=np.tile(np.repeat([0,1],a.patches_per_view),len(train_ids))
    for ep in range(1,a.epochs+1):
        start=time.monotonic()
        model.train()
        order=rng.permutation(len(ids))
        training_loss=0.
        opt.param_groups[0]["lr"]=(1e-4 if a.initialize else 3e-4)*(.25+.75*.5*(1+math.cos(math.pi*(ep-1)/a.epochs)))
        step=a.batch//a.bag
        for k in range(0,len(order),step):
            ind=order[k:k+step]
            ii,dd=ids[ind],domains[ind]
            jj=rng.integers(0,counts[ii,dd,None],size=(len(ii),a.bag))
            x=bank[ii[:,None],dd[:,None],jj].reshape(-1,64,64)
            x=randomize(to_gpu(x)).contiguous(memory_format=torch.channels_last)
            y=torch.as_tensor(writer[ii],device="cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred=model(x).reshape(len(ind),a.bag,8)
                loss=arc_loss(pred.mean(1),y)
                if a.bag>1:
                    loss=.75*loss+.25*arc_loss(pred.flatten(0,1),y.repeat_interleave(a.bag))
            loss.backward()
            opt.step()
            training_loss+=float(loss.detach())*len(ind)
            if k% (step*100)==0:
                print(f"epoch {ep} train {k+len(ind)}/{len(order)} loss {float(loss.detach()):.4f}",flush=True)
        val_logits=image_scores(model,bank,val_ids,counts,a.batch)
        val_results=analyze(val_logits,val,allowed)
        acc=float(np.mean([r["writer_id"]==r["pred8"] for r in val_results]))
        if acc>best:
            best=acc
            torch.save(model.state_dict(),a.out/"best.pt")
            measure=save_metrics(val_results,a.out/"val_raw.csv")
            write_json(a.out/"best.json",dict(epoch=ep,admitted=acc>=.75,**measure))
        note=dict(epoch=ep,loss=training_loss/len(order),raw_val=acc,best=best,seconds=time.monotonic()-start)
        history.append(note)
        write_csv(a.out/"train_history.csv",history)
        write_json(a.out/"status.json",dict(state="training",epochs=ep,best_raw_val=best,admitted=best>=.75))
        print(note,flush=True)
        if best>=.75:
            break
    write_json(a.out/"status.json",dict(state="complete",epochs=len(history),best_raw_val=best,
               admitted=best>=.75,seconds=time.monotonic()-began))


if __name__=="__main__":
    main()
