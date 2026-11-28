"""CPU-only SSIM rescoring of existing matched-ID images. No inference."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT=Path('assets/flux_writer20k_20261117')
OLD=Path('assets/writer_specialist_binary_20261117')
OUT=ROOT/'ssim_cpu_20261121'


def read_csv(path):
    with open(path,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def gray(path):
    with Image.open(path) as im:
        assert im.size==(256,256),(str(path),im.size)
        return np.asarray(im.convert('L'),dtype=np.float64)/255.


def ssim(a,b):
    """Gaussian11/sigma1.5, population covariance, data_range1, K1=.01/K2=.03."""
    def blur(x):return gaussian_filter(x,1.5,truncate=3.5,mode='constant',cval=0.)
    ua=blur(a);ub=blur(b)
    va=blur(a*a)-ua*ua;vb=blur(b*b)-ub*ub;cov=blur(a*b)-ua*ub
    field=((2*ua*ub+.01**2)*(2*cov+.03**2))/((ua*ua+ub*ub+.01**2)*(va+vb+.03**2))
    # First value matches the prior repository scorer's zero-padded full map.
    # Second excludes the 5px boundary, the usual Gaussian valid-region metric.
    return float(field.mean()),float(field[5:-5,5:-5].mean())


def variants(writer):
    found=[]
    for path in sorted((ROOT/'eval'/f'writer{writer}').glob('*/heldout')):
        if (path/'summary.json').exists():
            n=int(path.parent.name)
            found.append((f'20k+FLUX/{n:04d}',path))
    base=OLD/'eval/base'/f'writer{writer}'
    if (base/'summary.json').exists():found.append(('base30k',base))
    if writer==3:
        p=OLD/'eval/pt_B/writer3'
        if (p/'summary.json').exists():found.append(('old_pt_B',p))
    for stage in (('S1','S2') if writer==3 else ('H1','H2')):
        paths=sorted((OLD/'eval'/stage).glob('*/heldout/summary.json'))
        if paths:
            p=paths[-1].parent
            found.append((f'old_{stage}/{p.parent.name}',p))
    return found


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    details=[];summary=[];skipped=[]
    for writer in (3,6):
        rows=read_csv(ROOT/f'writer{writer}_valid.csv')
        assert len(rows)==32 and len({r['img_id'] for r in rows})==32
        assert all(int(r['calligrapher_id'])==writer for r in rows)
        gt={r['img_id']:(gray(r['image_path'])>=128/255.).astype(np.float64) for r in rows}
        paired=json.loads((ROOT/f'writer{writer}_paired.json').read_text())
        flux={p['gt']['img_id']:gray(p['flux']['image_path']) for p in paired}
        assert set(flux)<=set(gt)
        baseline=None
        for name,folder in variants(writer):
            missing=[r['img_id'] for r in rows if not (folder/(r['img_id']+'.png')).exists()]
            if missing:
                skipped.append(dict(writer=writer,variant=name,missing_img_ids=missing));continue
            arm=[]
            for row in rows:
                identity=row['img_id'];pred=gray(folder/(identity+'.png'))
                a,b=ssim(gt[identity],pred)
                rec=dict(writer=writer,variant=name,img_id=identity,character=row['character'],
                         script=int(row['script_id']),ssim_gt=a,ssim_gt_valid=b,
                         ssim_flux=None,ssim_flux_valid=None)
                if identity in flux:rec['ssim_flux'],rec['ssim_flux_valid']=ssim(flux[identity],pred)
                arm.append(rec);details.append(rec)
            score=dict(writer=writer,variant=name,n=len(arm),path=str(folder),
                       ssim_gt=float(np.mean([r['ssim_gt'] for r in arm])),
                       ssim_gt_valid=float(np.mean([r['ssim_gt_valid'] for r in arm])),
                       n_flux=len(flux),ssim_flux=float(np.mean([r['ssim_flux'] for r in arm if r['ssim_flux'] is not None])),
                       ssim_flux_valid=float(np.mean([r['ssim_flux_valid'] for r in arm if r['ssim_flux_valid'] is not None])))
            score['by_script']={str(s):dict(n=len(sub:=[r for r in arm if r['script']==s]),
                                            ssim_gt=float(np.mean([r['ssim_gt'] for r in sub])),
                                            ssim_gt_valid=float(np.mean([r['ssim_gt_valid'] for r in sub])))
                                for s in sorted(set(r['script'] for r in arm))}
            stored=json.loads((folder/'summary.json').read_text())[str(writer)]['ssim']
            score['stored_ssim']=stored;score['rescore_minus_stored']=score['ssim_gt']-stored
            if name=='20k+FLUX/0000':baseline=score['ssim_gt']
            score['delta_vs_20k']=score['ssim_gt']-baseline
            summary.append(score);print(json.dumps(score,ensure_ascii=False),flush=True)
    protocol=dict(device='CPU; CUDA hidden',numeric_precision='float64; compare uniformly rescored values, slight differences from historical float32 torch scores',reference='original GT threshold128, not thresholded predictions',
                  size=[256,256],color='PIL L grayscale',data_range=1,K1=.01,K2=.03,
                  window='11x11 Gaussian sigma1.5; population covariance',
                  primary='zero-padded full-map mean, matches historical repository scorer',
                  secondary='exclude5px border; Gaussian valid region',
                  aggregation='per-image SSIM then unweighted mean',
                  reused_inference='existing images; no model loading, no resampling',
                  flux='only actual held-out FLUX targets: writer3 n11, writer6 n7',
                  checked_utc=datetime.now(timezone.utc).isoformat())
    (OUT/'results.json').write_text(json.dumps(dict(protocol=protocol,summary=summary,skipped=skipped),ensure_ascii=False,indent=2),encoding='utf-8')
    for name,rs in [('per_image.csv',details),('summary.csv',[{k:v for k,v in r.items() if k!='by_script'} for r in summary])]:
        with open(OUT/name,'w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    lines=['# CPU SSIM comparison','',json.dumps(protocol,ensure_ascii=False),'',
           '|Writer|Variant|GT n|GT SSIM|Delta vs20k|FLUX n|FLUX SSIM|GT valid-region SSIM|',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in summary:lines.append(f"|{r['writer']}|{r['variant']}|{r['n']}|{r['ssim_gt']:.6f}|{r['delta_vs_20k']:+.6f}|{r['n_flux']}|{r['ssim_flux']:.6f}|{r['ssim_gt_valid']:.6f}|")
    lines+=['','SSIM measures structural similarity, not aesthetic quality or cursive correctness.',
            'Character-disjoint for posttraining; the original base may have seen some characters.',
            'Old H2 uses its last complete evaluation and is labeled with its actual step.',
            'Skipped: '+json.dumps(skipped,ensure_ascii=False)]
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    note=f'\n\nCPU SSIM comparison completed {protocol["checked_utc"]}: {OUT}/REPORT.md, results.json, per_image.csv; no GPU inference. {len(summary)} writer/variant entries, per-writer GT n32; FLUX reference n11/n7, kept separate; historical/full-map and valid-region definitions both saved. Skipped {len(skipped)} incomplete image sets.\n'
    for name in ('training.md','ckpts.md','1027.md','Data.md','Disk.md'):
        with open(name,'a',encoding='utf-8') as f:f.write(note)


if __name__=='__main__':main()
