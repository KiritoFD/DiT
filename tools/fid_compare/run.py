"""Matched CleanFID features on GPU; exact low-rank empirical FID (no PCA)."""
import csv
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')

import numpy as np
import torch
from cleanfid import fid
from cleanfid.features import build_feature_extractor

ROOT=Path('/root/Workspace/DiT')
OLD=ROOT/'assets/top8_merged_v4_20261127/cpu_eval'
NEW=ROOT/'assets/top8_clean_v5_train_20261128/cpu_eval'
OUT=ROOT/'assets/fid_compare_v4_v5_20261128'
RUNS=[('V4',step,OLD/f'{step:07d}') for step in (10000,20000,30000,40672)] + [
     ('clean_V5',step,NEW/f'{step:07d}') for step in (43172,45672,52500)]


def save(name,data):
    path=OUT/name
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)


def frechet(features,reference):
    x,y=features.astype(np.float64),reference.astype(np.float64)
    mx,my=x.mean(0),y.mean(0)
    x,y=x-mx,y-my
    # Nonzero singular values of normalized X Y^T give the covariance-root trace.
    # This is algebraically the full 2048-dimensional FID, not dimensionality reduction.
    trace=np.linalg.svd((x@y.T)/np.sqrt((len(x)-1)*(len(y)-1)),compute_uv=False).sum()
    value=np.square(mx-my).sum()+np.square(x).sum()/(len(x)-1)+np.square(y).sum()/(len(y)-1)-2*trace
    assert value>-1e-6,value
    return max(0.,float(value))


def feature_set(paths,tag,model):
    path=OUT/'features'/f'{tag}.npz'
    hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    key=hashlib.sha256('\n'.join(hashes).encode()).hexdigest()
    if path.exists():
        with np.load(path) as data:
            assert str(data['image_list_sha256'])==key
            return data['features']
    array=fid.get_files_features([str(p) for p in paths],model=model,num_workers=2,
        batch_size=8,device=torch.device('cuda'),mode='clean',verbose=False,description=tag)
    assert array.shape==(len(paths),2048) and np.isfinite(array).all()
    np.savez(path,features=array,image_list_sha256=key)
    return array


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'features').mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.cuda.reset_peak_memory_stats()
    model=build_feature_extractor('clean',device=torch.device('cuda'),use_dataparallel=False)
    source=OLD/'0040672'
    rows=list(csv.DictReader((source/'validation.csv').open(encoding='utf-8-sig')))
    assert len(rows)==200
    train=list(csv.DictReader((ROOT/'assets/top8_clean_v5_train_20261128/train.csv').open(encoding='utf-8-sig')))
    allowed={(r['calligrapher'],r['script']) for r in train}
    mask=np.asarray([(r['calligrapher'],r['script']) in allowed for r in rows])
    assert mask.sum()==154
    base=source/'eval_samples_ctrl/step0040672/eval200fix'
    gtpaths=[base/f'gt{i}.png' for i in range(200)]
    reference=feature_set(gtpaths,'GT200',model)
    save('protocol.json',dict(implementation='clean-fid',mode='clean',feature_dimension=2048,
        extractor='inception-2015-12-05.pt',weights_sha256=hashlib.sha256(Path('/tmp/inception-2015-12-05.pt').read_bytes()).hexdigest(),
        fid_computation='exact empirical FID via low-rank SVD of centered features; covariance ddof=1; no PCA',
        generated_resolution=256,feature_batch=8,feature_device='cuda',memory_fraction=.20,
        n_all=200,n_allowed=int(mask.sum()),allowed_slots=sorted(allowed),
        missing_allowed_eval_slots=sorted(allowed-{(r['calligrapher'],r['script']) for r in rows}),
        comparison='Same ordered sample IDs and image paths; one fixed GT reference; per-image EMA CPU incremental PNG for every checkpoint',
        caveat='Small-sample FID; fixed eval200 used for allocation tuning, not independent final test'))
    result=[]
    for phase,step,folder in RUNS:
        deadline=time.time()+900
        while not all((folder/'incremental'/f'{i:04d}.{ext}').is_file() for i in range(200) for ext in ('png','npy')):
            save('status.json',dict(state='waiting_for_eval',phase=phase,step=step,partial_results=result))
            if time.time()>deadline:raise TimeoutError(f'Evaluation incomplete: {folder}')
            time.sleep(30)
        current=list(csv.DictReader((folder/'validation.csv').open(encoding='utf-8-sig')))
        assert [(r['img_id'],r['character'],r['image_path']) for r in rows]==[(r['img_id'],r['character'],r['image_path']) for r in current]
        generated=feature_set([folder/'incremental'/f'{i:04d}.png' for i in range(200)],f'{phase}_{step}_individual_cpu',model)
        # A small full-rank subspace checks this algebra against CleanFID's sqrtm implementation.
        if not result:
            from scipy.linalg import sqrtm
            x,y=generated[:,:64].astype(np.float64),reference[:,:64].astype(np.float64)
            cx,cy=np.cov(x,rowvar=False),np.cov(y,rowvar=False)
            # Current SciPy removed sqrtm(disp=False); use its direct return value.
            root=sqrtm(cx@cy)
            assert np.max(np.abs(root.imag))<1e-6 if np.iscomplexobj(root) else True
            standard=np.square(x.mean(0)-y.mean(0)).sum()+np.trace(cx)+np.trace(cy)-2*np.trace(root).real
            assert abs(standard-frechet(x,y))<1e-5,(standard,frechet(x,y))
        metrics=json.loads((folder/'complete.json').read_text())['result']['eval200fix'] if (folder/'complete.json').exists() else {}
        record=dict(phase=phase,step=step,new_phase_steps=max(0,step-40672) if phase=='clean_V5' else None,
            fid_200=frechet(generated,reference),fid_allowed_154=frechet(generated[mask],reference[mask]),
            n=200,n_allowed=int(mask.sum()),ssim=metrics.get('ssim'),lpips=metrics.get('lpips'),
            image_source='per-image CPU incremental PNG',
            source=str(folder),gpu_peak_GiB=torch.cuda.max_memory_allocated()/2**30)
        result.append(record)
        save('results.json',result)
        print(json.dumps(record),flush=True)
    save('status.json',dict(state='complete',results=result,finished=time.time()))


if __name__=='__main__':main()
