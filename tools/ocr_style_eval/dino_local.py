"""Historical DINOv2-S/14 T2 probe on downloaded local eval images."""
import csv
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from transformers import Dinov2Config,Dinov2Model
from safetensors.torch import load_file
from tools.probe_style_separability import run
from tools.ocr_style_eval.style_cpu import transfer

ROOT=Path('G:/GitHub/DiT/assets/remote96_eval_20261121')
OUT=ROOT/'local_dino_style'
WEIGHTS=Path('G:/GitHub/DiT/pretrained_models/dinov2_vits14_pretrain.safetensors')


def save(path,value):
    p=path.with_suffix(path.suffix+'.tmp');p.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');p.replace(path)


def load_teacher():
    state=load_file(str(WEIGHTS),device='cpu')
    model=Dinov2Model(Dinov2Config(image_size=224,patch_size=14,hidden_size=384,
        num_hidden_layers=12,num_attention_heads=6,intermediate_size=1536,
        hidden_act='gelu',layer_norm_eps=1e-6,layer_scale_init_value=1.,num_register_tokens=0))
    # Exact historical _load_local_dinov2 position-grid preprocessing.
    pe=state['embeddings.position_embeddings'];size=16
    if pe.shape[1]!=1+size*size:
        n=int(round((pe.shape[1]-1)**.5))
        p=pe[:,1:].reshape(1,n,n,-1).permute(0,3,1,2)
        p=F.interpolate(p,size=(size,size),mode='bicubic',align_corners=False)
        state['embeddings.position_embeddings']=torch.cat([pe[:,:1],p.permute(0,2,3,1).reshape(1,size*size,-1)],1)
    model.load_state_dict(state,strict=True)
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def features(model,paths,cache,device):
    if cache.exists():return np.load(cache)
    mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    result=[]
    for first in range(0,len(paths),8):
        arrays=[]
        for p in paths[first:first+8]:
            with Image.open(p) as im:
                arrays.append(np.asarray(im.convert('RGB').resize((256,256),Image.Resampling.BILINEAR),dtype=np.float32).transpose(2,0,1)/255)
        x=torch.from_numpy(np.stack(arrays)).to(device)
        result.append(model((x-mean)/std).last_hidden_state[:,0].float().cpu().numpy())
    value=np.concatenate(result).astype(np.float32);assert value.shape==(len(paths),384)
    np.save(cache,value);return value


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.20)
    with open(ROOT/'image_index_local.csv',encoding='utf-8-sig',newline='') as f:allrows=list(csv.DictReader(f))
    rows=[r for r in allrows if r['variant']=='base20k'];assert len(rows)==200
    names=list(dict.fromkeys(r['variant'] for r in allrows));assert len(names)==15
    labels=np.array([int(r['writer_id']) for r in rows]);chars=np.array([r['character'] for r in rows])
    model=load_teacher().to(device);began=time.monotonic()
    gt=features(model,[r['gt_binary'] for r in rows],OUT/'gt_binary.npy',device)
    raw=features(model,[r['gt_raw'] for r in rows],OUT/'gt_raw.npy',device)
    calibration=dict(binary=run(gt,labels,chars,'DINO-S binaryGT'),original=run(raw,labels,chars,'DINO-S rawGT'),gt_to_gt=transfer(gt,gt,labels,chars))
    save(OUT/'gt_calibration.json',calibration);summaries=[]
    print('GT',calibration['binary'],flush=True)
    for name in names:
        paths=[str(ROOT/'eval/samples'/name/(r['img_id']+'.png')) for r in rows]
        x=features(model,paths,OUT/(name+'.npy'),device)
        probe=run(x,labels,chars,name+' DINO-S');cross=transfer(gt,x,labels,chars)
        result=dict(variant=name,n=200,centroid_cv=probe['acc_centroid'],ridge_cv=probe['acc_logreg'],
                    gt_trained_ridge=cross['accuracy'],gt_trained_macro8=cross['macro8'],
                    by_writer=cross['by_writer'],perm_centroid=probe['perm_mean'])
        summaries.append(result);save(OUT/(name+'.json'),dict(summary=result,probe=probe,transfer=cross))
        save(OUT/'results.json',dict(protocol=dict(weights=str(WEIGHTS),weight_bytes=WEIGHTS.stat().st_size,
            backbone='DINOv2-S/14',historical_loader='HF config224, PE resized bicubic to16x16 before loading',
            input='256x256 PIL bilinear, ImageNet normalization, FP32 CLS',groups='character',folds=5,seed=0,
            ridge_lambda=.01,permutations=3,device=device,local_gpu_allocator_fraction=.20 if device=='cuda' else None),
            gt_calibration=calibration,summary=summaries))
        save(OUT/'status.json',dict(state='evaluating',done=len(summaries),total=15,seconds=time.monotonic()-began))
        print(result,flush=True)
    with open(OUT/'summary.csv','w',encoding='utf-8-sig',newline='') as f:
        values=[{k:v for k,v in r.items() if k!='by_writer'} for r in summaries]
        writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    save(OUT/'status.json',dict(state='complete',variants=15,images=3000,seconds=time.monotonic()-began))


if __name__=='__main__':
    try:main()
    except BaseException as error:
        OUT.mkdir(exist_ok=True);save(OUT/'status.json',dict(state='failed',error=repr(error)));raise
