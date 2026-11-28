"""Attach measured training FM-MSE snapshots to completed all8 SSIM results."""
import csv
import json
from pathlib import Path
import numpy as np
from .score_all8 import OUT,ROOT,OLD,TOP
from tools.writer_specialist.data import save_json


def mse(variant):
    field='step'
    if variant.startswith('flux_w'):
        prefix,number=variant.rsplit('_',1);writer=int(prefix[-1]);number=int(number)
        path=ROOT/f'runs/writer{writer}/train.jsonl';field='update'
    elif variant.startswith('base'):
        number=int(variant[4:-1])*1000;path=TOP/'runs/S4_binary_scratch/train.jsonl'
    elif variant=='old_pt_B':
        number=35000;path=TOP/'runs/pt_B/train.jsonl'
    else:
        _,stage,number=variant.split('_');number=int(number);path=OLD/f'runs/{stage}/train.jsonl'
    matches=[r for line in path.read_text().splitlines() if (r:=json.loads(line)).get(field)==number]
    assert matches,(variant,str(path),field,number)
    return float(matches[-1]['fm']),dict(path=str(path),field=field,step=number)


def main():
    status=json.loads((OUT/'status.json').read_text())
    assert status['state']=='complete' and status['variants']==15 and status['images']==3000,status
    results=json.loads((OUT/'results.json').read_text());summaries=results['summary']
    base=next(r for r in summaries if r['variant']=='base20k')
    for r in summaries:
        r['training_fm_mse'],r['training_mse_source']=mse(r['variant'])
        r['delta_vs20k']=r['ssim']-base['ssim']
        if r['variant'].startswith('flux_w'):
            target=int(r['variant'].split('_')[1][-1])
            r['delta_other7_macro_vs20k']=float(np.mean([r['by_writer'][str(w)]['ssim']-base['by_writer'][str(w)]['ssim'] for w in range(8) if w!=target]))
    results['training_mse_definition']='Single logged training batch FM velocity-MSE at the corresponding update; different targets/augmentations are not directly comparable.'
    save_json(OUT/'results_with_mse.json',results)
    flat=[{k:r[k] for k in ('variant','n','ssim','ssim_macro8','training_fm_mse','delta_vs20k','ssim_valid')} for r in summaries]
    with open(OUT/'summary_with_mse.csv','w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines=['# 全8书家 test200：SSIM与训练MSE','',
           '全部15个checkpoint各重新生成200张预测，合计3000张，覆盖同一组8位书家。',
           'EMA、Heun50/NFE100、CFG1、固定seed90+img_id、原S4 VAE；GPU1小batch补推理，SSIM仅CPU计算。',
           'SSIM：256灰度，原GT二值化阈值128，预测不二值化；Gaussian11/sigma1.5/总体协方差，沿用项目全图均值定义。','',
           '|Checkpoint|整体SSIM（200图平均）|8书家等权SSIM|训练FM-MSE|相对20k整体变化|',
           '|---|---:|---:|---:|---:|']
    for r in summaries:lines.append(f"|{r['variant']}|{r['ssim']:.6f}|{r['ssim_macro8']:.6f}|{r['training_fm_mse']:.6f}|{r['delta_vs20k']:+.6f}|")
    lines+=['','训练MSE是对应训练步的单个batch日志，不是验证MSE；基座是全书家混合训练，FLUX分支是对应单书家优化图，旧分支配方也不同，MSE不能据此横向排名。',
            'test200书家数量：'+json.dumps(results['protocol']['writer_counts'],ensure_ascii=False),
            '既包含按200图平均，也包含每位书家先平均再对8人等权的口径。',
            '原32张专项面板的SSIM不能代替此处整体指标。','',
            '## 分书家SSIM','', '|Checkpoint|'+'|'.join(f'Writer{i}' for i in range(8))+'|','|---|'+'---:|'*8]
    for r in summaries:lines.append('|'+r['variant']+'|'+'|'.join(f"{r['by_writer'][str(i)]['ssim']:.6f}" for i in range(8))+'|')
    (OUT/'REPORT_WITH_MSE.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for r in flat:print(json.dumps(r),flush=True)


if __name__=='__main__':main()
