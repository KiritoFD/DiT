"""CPU LPIPS-VGG follower for all8 inference, with complete metric matrices."""
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import csv
import argparse
import numpy as np
from PIL import Image
import torch
import lpips
from tools.writer_specialist.data import TOP,read_csv,save_json
from .score_all8 import OUT
from .score_ssim import gray
from .report_all8 import mse

DEVICE='cpu'
BATCH=8


def report(scores,rows):
    ssim_results=json.loads((OUT/'results.json').read_text())
    lookup={r['variant']:r for r in ssim_results['summary']}
    joined=[]
    for result in scores:
        row=dict(lookup[result['variant']])
        row['lpips']=result['lpips'];row['lpips_macro8']=result['lpips_macro8']
        row['lpips_by_writer']=result['by_writer'];row['training_fm_mse'],row['mse_source']=mse(row['variant'])
        joined.append(row)
    names={int(r['calligrapher_id']):r['calligrapher'].strip() for r in rows}
    save_json(OUT/'all_metrics.json',dict(protocol=ssim_results['protocol'],
        lpips_protocol=dict(device=DEVICE,net='VGG',version='0.1',dtype='float32',batch=BATCH,
            input='RGB256 [-1,1], original binary GT, unthresholded predictions',
            reduction='per image then unweighted image mean',
            meaning='lower is better'),writer_names=names,results=joined))
    for metric in ['ssim','lpips']:
        flat=[]
        for r in joined:
            by=r['by_writer'] if metric=='ssim' else r['lpips_by_writer']
            item=dict(variant=r['variant'])
            item.update({names[w]:by[str(w)][metric] for w in range(8)})
            item.update(overall=r[metric],macro8=r[metric+'_macro8'],training_fm_mse=r['training_fm_mse'])
            flat.append(item)
        if flat:
            with open(OUT/(metric+'_all8.csv'),'w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines=['# 全8书家：所有checkpoint的SSIM与LPIPS','',
           f'已完成 {len(joined)}/15 个checkpoint。每个200张、同一test200、EMA、Heun50/CFG1、固定逐图噪声。',
           'SSIM：256灰度、Gaussian11/sigma1.5/全图均值，与二值GT对比；越高越好。',
           f'LPIPS：VGG v0.1、256 RGB、[-1,1]、原二值GT与未经二值化的预测；越低越好。设备{DEVICE}，SSIM仅CPU。',
           '整体平均按200张图平均，8人等权是先按各书家平均再取8人均值。','']
    for metric in ['ssim','lpips']:
        lines+=['## '+metric.upper(),'', '|Checkpoint|'+'|'.join(names[w] for w in range(8))+'|整体平均|8人等权|',
                '|---|'+'---:|'*10]
        for r in joined:
            by=r['by_writer'] if metric=='ssim' else r['lpips_by_writer']
            lines.append('|'+r['variant']+'|'+'|'.join(f"{by[str(w)][metric]:.6f}" for w in range(8))+f"|{r[metric]:.6f}|{r[metric+'_macro8']:.6f}|")
        lines+=['']
    lines+=['## 对应训练MSE','', '|Checkpoint|训练FM-MSE|','|---|---:|']
    lines += [f"|{r['variant']}|{r['training_fm_mse']:.6f}|" for r in joined]
    lines+=['','训练MSE为对应checkpoint训练步的单batch日志，非验证MSE；不同目标/训练书家/STD配方不可直接横向排名。',
            'Writer人数：'+json.dumps(ssim_results['protocol']['writer_counts'],ensure_ascii=False)]
    (OUT/'ALL_METRICS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


@torch.inference_mode()
def main():
    global DEVICE,BATCH
    parser=argparse.ArgumentParser();parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--batch',type=int,default=8);args=parser.parse_args();DEVICE=args.device;BATCH=args.batch
    torch.set_num_threads(8);torch.set_num_interop_threads(1)
    if DEVICE=='cuda':
        torch.cuda.set_per_process_memory_fraction(.04)
        torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    OUT.mkdir(parents=True,exist_ok=True)
    rows=read_csv(TOP/'eval/eval_test200.csv')
    targets=torch.from_numpy(np.stack([np.repeat((gray(r['image_path'])>=128/255.)[None],3,axis=0) for r in rows])).float()*2-1
    model=lpips.LPIPS(net='vgg',version='0.1',verbose=False).eval().requires_grad_(False).to(DEVICE)
    scores=[];known=set();began=time.monotonic()
    while True:
        file=OUT/'results.json'
        results=json.loads(file.read_text())['summary'] if file.exists() else []
        for entry in results:
            name=entry['variant']
            if name in known:continue
            target=OUT/'metrics'/(name+'_lpips_'+DEVICE+'.json')
            if target.exists():result=json.loads(target.read_text())
            else:
                start=time.monotonic();records=[]
                for first in range(0,len(rows),BATCH):
                    rs=rows[first:first+BATCH]
                    arrays=[]
                    for row in rs:
                        with Image.open(OUT/'samples'/name/(row['img_id']+'.png')) as im:
                            arrays.append(np.asarray(im.convert('RGB'),dtype=np.float32).transpose(2,0,1)/127.5-1)
                    predictions=torch.from_numpy(np.stack(arrays)).to(DEVICE)
                    values=model(predictions,targets[first:first+len(rs)].to(DEVICE)).reshape(-1).cpu().tolist()
                    assert all(np.isfinite(values))
                    for row,value in zip(rs,values):records.append(dict(img_id=row['img_id'],writer=int(row['calligrapher_id']),lpips=value))
                grouped={str(w):dict(n=len(sub:=[r for r in records if r['writer']==w]),
                                    lpips=float(np.mean([r['lpips'] for r in sub]))) for w in range(8)}
                result=dict(variant=name,n=len(records),lpips=float(np.mean([r['lpips'] for r in records])),
                            lpips_macro8=float(np.mean([r['lpips'] for r in grouped.values()])),
                            by_writer=grouped,per_image=records,seconds=time.monotonic()-start)
                save_json(target,result)
            scores.append(result);known.add(name)
            report(scores,rows)
            print(json.dumps({k:v for k,v in result.items() if k not in ['by_writer','per_image']}),flush=True)
            save_json(OUT/'lpips_status.json',dict(state='scoring',done=len(scores),total=15,seconds=time.monotonic()-began))
        if len(scores)==15:break
        status_path=OUT/'status.json'
        status=json.loads(status_path.read_text()) if status_path.exists() else {}
        if status.get('state')=='failed':raise RuntimeError('Inference failed: '+str(status))
        if status.get('state')=='complete' and len(scores)!=15:raise RuntimeError('Missing checkpoint')
        time.sleep(10)
    report(scores,rows)
    save_json(OUT/'lpips_status.json',dict(state='complete',done=15,n_per_checkpoint=200,
                 seconds=time.monotonic()-began,completed_utc=datetime.now(timezone.utc).isoformat()))
    note=f'\nAll8 SSIM + LPIPS-VGG completed: {OUT}/ALL_METRICS.md, ssim_all8.csv, lpips_all8.csv, all_metrics.json. All15 checkpoints x200 predictions, all8 writer columns and image-average/macro8-average. SSIM CPU, LPIPS {DEVICE}, native precision and input contracts recorded.\n'
    for p in ['training.md','ckpts.md','1027.md','Data.md','Disk.md']:
        with open(p,'a',encoding='utf-8') as f:f.write(note)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        save_json(OUT/'lpips_status.json',dict(state='failed',error=repr(error)))
        raise
