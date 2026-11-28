"""Historical dedicated single-character Duguang OCR, exact panel protocol."""
from datetime import datetime,timezone
import csv
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT=Path('G:/GitHub/DiT/assets/remote96_eval_20261121')
ASSETS=ROOT/'ocr_assets/duguang_singlechar'
OUT=ROOT/'local_ocr_duguang'


def save(path,value):
    p=path.with_suffix(path.suffix+'.tmp');p.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');p.replace(path)


def load_image(path):
    with Image.open(path) as im:
        im=im.convert('L');w,h=im.size
        width=int(np.clip(round(32*w/h),16,320))
        x=np.asarray(im.resize((width,32),Image.Resampling.BICUBIC),dtype=np.float32)/255
    return torch.from_numpy((x-.5)/.5)[None]


def aggregate(records,gt_correct):
    def one(rs):
        covered=[r for r in rs if r['covered']]
        good=[r for r in covered if r['img_id'] in gt_correct]
        return dict(n_all=len(rs),n=len(covered),coverage=len(covered)/len(rs),
                    top1=float(np.mean([r['top1'] for r in covered])) if covered else None,
                    top5=float(np.mean([r['top5'] for r in covered])) if covered else None,
                    margin=float(np.mean([r['margin'] for r in covered])) if covered else None,
                    correct_count=sum(r['top1'] for r in covered),
                    gt_recognizable_n=len(good),gt_recognizable_top1=float(np.mean([r['top1'] for r in good])) if good else None)
    result=one(records)
    result['by_writer']={str(w):one([r for r in records if r['writer_id']==w]) for w in range(8)}
    result['by_script']={str(s):one([r for r in records if r['script_id']==s]) for s in sorted({r['script_id'] for r in records})}
    result['macro8_top1']=float(np.mean([r['top1'] for r in result['by_writer'].values() if r['top1'] is not None]))
    return result


def report(summaries,calibration,rows,protocol):
    save(OUT/'results.json',dict(protocol=protocol,gt_calibration=calibration,summary=summaries))
    names={int(r['writer_id']):r['writer'].strip() for r in rows}
    for metric in ['top1','top5']:
        flat=[dict(variant=r['variant'],**{names[w]:r['by_writer'][str(w)][metric] for w in range(8)},
                  overall=r[metric],n=r['n'],n_all=r['n_all'],macro8_top1=r['macro8_top1']) for r in summaries]
        if flat:
            with open(OUT/('by_writer_'+metric+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines=['# 专用单字OCR：读光 ConvNextViT','',
           f'完成{len(summaries)}/15个checkpoint，每个200张；本表不含RapidOCR/Paddle流水线结果。',
           '模型与旧历史面板相同：duguang_ft_ext.pt + 原vocab；灰度、等比例高度32、bicubic、[-1,1]；选择最大原始logit的timestep，再取Top1/Top5。',
           '严格按img_id配对；字表外样本单列，不混入可评字分母。','',
           f"GT原图：Top1 {calibration['raw']['top1']:.2%}, Top5 {calibration['raw']['top5']:.2%}；GT二值：Top1 {calibration['binary']['top1']:.2%}, Top5 {calibration['binary']['top5']:.2%}。",
           f"字表覆盖{calibration['binary']['n']}/200，未覆盖：{', '.join(protocol['uncovered_characters']) or '无'}。",'',
           '|Checkpoint|可评n|Top1|Top5|GT可识别子集Top1|子集n|','|---|---:|---:|---:|---:|---:|']
    for r in summaries:
        v=r['gt_recognizable_top1'];text=f'{v:.2%}' if v is not None else '—'
        lines.append(f"|{r['variant']}|{r['n']}|{r['top1']:.2%}|{r['top5']:.2%}|{text}|{r['gt_recognizable_n']}|")
    for metric in ['top1','top5']:
        lines+=['','## 分书家 '+metric,'', '|Checkpoint|'+'|'.join(names[w] for w in range(8))+'|整体|','|---|'+'---:|'*9]
        for r in summaries:lines.append('|'+r['variant']+'|'+'|'.join(f"{r['by_writer'][str(w)][metric]:.2%}" if r['by_writer'][str(w)][metric] is not None else '—' for w in range(8))+f"|{r[metric]:.2%}|")
    lines+=['','## GT校准与覆盖','', '|书家|总n|可评n|原GT Top1|二值GT Top1|二值GT Top5|','|---|---:|---:|---:|---:|---:|']
    for w in range(8):
        a=calibration['raw']['by_writer'][str(w)];b=calibration['binary']['by_writer'][str(w)]
        lines.append(f"|{names[w]}|{b['n_all']}|{b['n']}|{a['top1']:.2%}|{b['top1']:.2%}|{b['top5']:.2%}|")
    lines+=['','同一识别器也可能不熟悉某些草法，需结合GT参考和作者风格探针；OCR分数不等同审美质量。',
            '只做推理，没有重新训练OCR或按本批测试集调参。']
    (OUT/'OCR_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


@torch.inference_mode()
def main():
    sys.stdout.reconfigure(encoding='utf-8');OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':torch.cuda.set_per_process_memory_fraction(.15)
    vocab=[x.strip() for x in (ASSETS/'vocab.txt').read_text(encoding='utf-8').splitlines()]
    char2idx={c:i+1 for i,c in enumerate(vocab)};idx2char={i+1:c for i,c in enumerate(vocab)};idx2char[0]='<blank>'
    spec=importlib.util.spec_from_file_location('restored_duguang_model',ASSETS/'duguang_model.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    ck=torch.load(ASSETS/'duguang_ft_ext.pt',map_location='cpu',weights_only=False)
    model=module.DuguangOCR(vocab_size=len(vocab)+1)
    model.load_state_dict(ck['model'],strict=True);model=model.to(device).eval().requires_grad_(False)
    del ck
    with open(ROOT/'image_index_local.csv',encoding='utf-8-sig',newline='') as f:allrows=list(csv.DictReader(f))
    rows=[r for r in allrows if r['variant']=='base20k'];assert len(rows)==200
    variants=list(dict.fromkeys(r['variant'] for r in allrows));assert len(variants)==15
    protocol=dict(model='Dedicated single-character Duguang ConvNextViT, historical P125/F-plan evaluator',
                  provenance=json.loads((ASSETS/'MODEL_PROVENANCE.json').read_text(encoding='utf-8')),
                  vocab_size=len(vocab)+1,loading='strict=True, all keys matched',device=device,batch=16,
                  input='gray, bicubic, height32, aspect-preserved width clip16..320, [-1,1]',
                  pooling='max raw logit timestep, then softmax Top1/Top5',
                  label_rule='exact original character, +1 vocabulary index; OOV excluded and disclosed',
                  covered_rows=sum(r['character'] in char2idx for r in rows),
                  uncovered_characters=sorted({r['character'] for r in rows if r['character'] not in char2idx}),
                  created_utc=datetime.now(timezone.utc).isoformat())
    save(OUT/'protocol.json',protocol);print('PROTOCOL '+json.dumps(protocol,ensure_ascii=False),flush=True)
    journal=OUT/'predictions.jsonl';done={}
    if journal.exists():
        for line in journal.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r=json.loads(line);done[r['group'],r['img_id']]=r
    log=open(journal,'a',encoding='utf-8',buffering=1);began=time.monotonic()
    def recognize(group,paths):
        records={r['img_id']:done[group,r['img_id']] for r in rows if (group,r['img_id']) in done}
        todo=[(r,p) for r,p in zip(rows,paths) if r['img_id'] not in records]
        for first in range(0,len(todo),16):
            batch=todo[first:first+16];x=torch.stack([load_image(p) for _,p in batch]).to(device)
            logits=model(x).float().cpu();peak=logits.max(-1).values.argmax(-1)
            probabilities=F.softmax(logits[torch.arange(len(batch)),peak],dim=-1)
            top_probs,top_indices=probabilities.topk(5,dim=-1)
            for k,(row,path) in enumerate(batch):
                label=row['character'];target=char2idx.get(label);ids=top_indices[k].tolist()
                if target is not None:
                    mask=torch.ones(len(vocab)+1,dtype=torch.bool);mask[target]=False
                    margin=float(probabilities[k,target]-probabilities[k,mask].max())
                else:margin=None
                rec=dict(group=group,img_id=row['img_id'],writer_id=int(row['writer_id']),writer=row['writer'].strip(),
                         script_id=int(row['script_id']),character=label,covered=target is not None,
                         prediction=idx2char[ids[0]],top5_predictions=[idx2char[i] for i in ids],
                         confidence=float(top_probs[k,0]),margin=margin,
                         top1=ids[0]==target if target is not None else None,
                         top5=target in ids if target is not None else None)
                records[row['img_id']]=rec;done[group,row['img_id']]=rec;log.write(json.dumps(rec,ensure_ascii=False)+'\n')
        assert len(records)==200
        return [records[r['img_id']] for r in rows]
    gt_raw=recognize('GT_raw',[r['gt_raw'] for r in rows]);gt_binary=recognize('GT_binary',[r['gt_binary'] for r in rows])
    raw_correct={r['img_id'] for r in gt_raw if r['top1']};correct={r['img_id'] for r in gt_binary if r['top1']}
    calibration=dict(raw=aggregate(gt_raw,raw_correct),binary=aggregate(gt_binary,correct))
    save(OUT/'gt_calibration.json',calibration)
    print('GT '+json.dumps({k:{f:v[f] for f in ['n','n_all','top1','top5']} for k,v in calibration.items()}),flush=True)
    summaries=[]
    for name in variants:
        records=recognize(name,[str(ROOT/'eval/samples'/name/(r['img_id']+'.png')) for r in rows])
        result=dict(variant=name,**aggregate(records,correct));summaries.append(result)
        report(summaries,calibration,rows,protocol)
        save(OUT/'status.json',dict(state='evaluating',done=len(summaries),total=15,seconds=time.monotonic()-began))
        print(json.dumps({k:result[k] for k in ['variant','n','top1','top5','gt_recognizable_top1']}),flush=True)
    log.close();assert len(done)==3400
    save(OUT/'status.json',dict(state='complete',variants=15,images=3000,gt_images=400,records=3400,
                              seconds=time.monotonic()-began,completed_utc=datetime.now(timezone.utc).isoformat()))


if __name__=='__main__':
    try:main()
    except BaseException as error:
        OUT.mkdir(exist_ok=True);save(OUT/'status.json',dict(state='failed',error=repr(error)));raise
