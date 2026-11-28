"""Paired raw/FLUX stroke patches with a global character holdout."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

import cv2
import numpy as np
from skimage.morphology import skeletonize

from tools.eval1123.run import OUT as V1, TOP, rows, write_csv, write_json
from tools.eval1123.v11 import OUT as V11

DEST=V1.with_name("five_dimension_eval_1123_final")
OUT=DEST/"probe"
PATCH=64
COUNT=16


def balanced_split(records):
    chars=sorted({r["character"] for r in records})
    cells=sorted({(r["writer_id"],r["script_id"]) for r in records})
    char_lookup={c:i for i,c in enumerate(chars)}
    cell_lookup={c:i for i,c in enumerate(cells)}
    matrix=np.zeros((len(chars),len(cells)),dtype=np.float64)
    for r in records:
        matrix[char_lookup[r["character"]],cell_lookup[r["writer_id"],r["script_id"]]]+=1
    target=matrix.sum(0)*.20
    rng=np.random.default_rng(1123)
    best=np.inf
    choice=None
    for _ in range(512):
        chosen=rng.choice(len(chars),round(.2*len(chars)),replace=False)
        counts=matrix[chosen].sum(0)
        loss=np.mean(((counts-target)/np.maximum(target,1))**2)
        if (counts>0).all() and (counts<matrix.sum(0)).all() and loss<best:
            best,choice=loss,chosen
    assert choice is not None
    return {chars[i] for i in choice}


def crop(path):
    gray=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(path)
    if gray.shape != (256,256):
        gray=cv2.resize(gray,(256,256),interpolation=cv2.INTER_AREA)
    x=255-gray
    threshold,_=cv2.threshold(x,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    b=(x>=np.clip(threshold,64,192)).astype(np.uint8)
    _, ids, stats, _=cv2.connectedComponentsWithStats(b,connectivity=8)
    keep=stats[:,cv2.CC_STAT_AREA]>=16
    keep[0]=False
    clean=keep[ids].astype(np.uint8)
    bg=cv2.dilate(clean,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))==0
    core=cv2.erode(clean,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
    core=core if core.any() else clean>0
    if core.any() and bg.any():
        low,high=np.percentile(gray[core],5),np.percentile(gray[bg],90)
        if high-low>=16:
            gray=np.rint(np.clip((gray.astype(np.float32)-low)/(high-low),0,1)*255).astype(np.uint8)
    coverage=cv2.boxFilter(clean.astype(np.float32),-1,(PATCH,PATCH),borderType=cv2.BORDER_CONSTANT)
    pos=np.argwhere(skeletonize(clean.astype(bool)) & (coverage>=.12) & (coverage<=.65))
    boxes=np.full((COUNT,PATCH,PATCH),255,np.uint8)
    if not len(pos):
        return boxes,0
    padded=np.pad(gray,PATCH//2,constant_values=255)
    count=min(COUNT,len(pos))
    pos=pos.astype(np.int32)
    current=int(np.argmin(((pos-pos.mean(0))**2).sum(1)))
    d=np.full(len(pos),np.inf)
    for k in range(count):
        y,x=pos[current]
        boxes[k]=padded[y:y+PATCH,x:x+PATCH]
        d=np.minimum(d,((pos-pos[current])**2).sum(1))
        d[current]=-1
        current=int(d.argmax())
    return boxes,count


def build_pair(row):
    raw,a=crop(row["raw_path"])
    flux,b=crop(row["flux_path"])
    return np.stack((raw,flux)),(a,b)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"data_ready.json").exists():
        return
    cv2.setNumThreads(1)
    all_rows=rows(V1/"per_image.csv")
    unwanted={r["character"] for r in all_rows if r["group"]=="base20k"}
    raw={int(r["img_id"]):r["image_path"] for r in rows(TOP/"train.csv")}
    frames=np.load(V11/"framing.npz")["values"]
    paired=[]
    for row, (length, _) in zip(all_rows,frames,strict=True):
        if row["group"]!="flux_ref" or row["character"] in unwanted or int(length)>=90 or not float(row["ink_ratio"]):
            continue
        key=int(row["img_id"])
        paired.append(dict(img_id=key,writer_id=int(row["writer_id"]),script_id=int(row["script_id"]),
                           character=row["character"],raw_path=raw[key],flux_path=row["path"]))
    assert len({r["img_id"] for r in paired})==len(paired)
    bank=np.lib.format.open_memmap(OUT/"patches.npy",mode="w+",dtype=np.uint8,shape=(len(paired),2,COUNT,PATCH,PATCH))
    valid=[]
    with ThreadPoolExecutor(8) as pool:
        # Keep the completed-patch queue bounded on Windows.
        for start in range(0,len(paired),128):
            for i,(patch,n) in enumerate(pool.map(build_pair,paired[start:start+128]),start):
                if min(n)>0:
                    bank[i]=patch
                    valid.append(dict(paired[i],index=i,n_raw=n[0],n_flux=n[1]))
            if start%1024==0:
                print(f"Prepared {min(start+128,len(paired))}/{len(paired)} image pairs",flush=True)
    bank.flush()
    chars=balanced_split(valid)
    for r in valid:
        r["split"]="val" if r["character"] in chars else "train"
    assert not ({r["character"] for r in valid if r["split"]=="train"}&chars)
    counts=Counter((r["split"],r["writer_id"],r["script_id"]) for r in valid)
    write_csv(OUT/"panel.csv",valid)
    write_csv(OUT/"split_audit.csv",[dict(split=s,writer_id=w,script_id=k,images=n) for (s,w,k),n in sorted(counts.items())])
    write_json(OUT/"data_ready.json",dict(pairs=len(valid),invalid_patches=len(paired)-len(valid),
               train=sum(r["split"]=="train" for r in valid),val=sum(r["split"]=="val" for r in valid),
               train_chars=len({r["character"] for r in valid}-chars),val_chars=len(chars),
               excluded_test_chars=len(unwanted)))


if __name__=="__main__":
    main()
