"""Restored historical RapidOCR1.3.24 PP-OCRv4 evaluation on local assets."""
from datetime import datetime,timezone
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image

ROOT=Path('G:/GitHub/DiT/assets/remote96_eval_20261121')
RUNTIME=ROOT/'ocr_assets/legacy_rapidocr_v4'
OUT=ROOT/'local_ocr_rapidocr_v4'
sys.path.insert(0,str(RUNTIME))
from rapidocr_onnxruntime import RapidOCR
from opencc import OpenCC


def save(path,data):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)


def stats(records,reference):
    exact_gt={r['img_id'] for r in reference if r['exact']}
    relaxed_gt={r['img_id'] for r in reference if r['relaxed']}
    def agg(rs):
        n=len(rs)
        a=[r for r in rs if r['img_id'] in exact_gt];b=[r for r in rs if r['img_id'] in relaxed_gt]
        return dict(n=n,exact=float(np.mean([r['exact'] for r in rs])),
                    relaxed=float(np.mean([r['relaxed'] for r in rs])),
                    full_output_exact=float(np.mean([r['full_output_exact'] for r in rs])),
                    empty=sum(r['empty'] for r in rs),multi_char=sum(r['multi_char'] for r in rs),
                    gt_recognizable_exact_n=len(a),gt_recognizable_exact=float(np.mean([r['exact'] for r in a])) if a else None,
                    gt_recognizable_relaxed_n=len(b),gt_recognizable_relaxed=float(np.mean([r['relaxed'] for r in b])) if b else None)
    result=agg(records)
    result['by_writer']={str(w):agg([r for r in records if r['writer_id']==w]) for w in range(8)}
    result['macro8_exact']=float(np.mean([x['exact'] for x in result['by_writer'].values()]))
    result['macro8_relaxed']=float(np.mean([x['relaxed'] for x in result['by_writer'].values()]))
    result['by_script']={str(s):agg([r for r in records if r['script_id']==s]) for s in sorted({r['script_id'] for r in records})}
    return result


def report(results,rows,calibration,protocol):
    save(OUT/'results.json',dict(protocol=protocol,gt_calibration=calibration,summary=results))
    names={int(r['writer_id']):r['writer'].strip() for r in rows}
    flat=[{k:v for k,v in r.items() if k not in ['by_writer','by_script']} for r in results]
    if flat:
        with open(OUT/'summary.csv','w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    for metric in ('exact','relaxed'):
        values=[dict(variant=r['variant'],**{names[w]:r['by_writer'][str(w)][metric] for w in range(8)},
                     overall=r[metric],macro8=r['macro8_'+metric]) for r in results]
        if values:
            with open(OUT/('by_writer_'+metric+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    lines=['# 本地OCR：历史RapidOCR / PP-OCRv4','',
           f'已完成{len(results)}/15个checkpoint，每个200张。权重和代码从4090旧环境恢复，RapidOCR1.3.24；CPU执行。',
           '保持旧评测：四周40%白边，完整det+cls+rec流水线，默认检测/识别阈值；历史exact取拼接输出首字，与字符标签严格匹配；relaxed用OpenCC0.1.7 t2s。',
           '同时保存完整输出exact、多字/空识别、原始文本及置信度。无标签或STD提示。','',
           f"GT原图：exact={calibration['raw']['exact']:.2%}, relaxed={calibration['raw']['relaxed']:.2%}; GT二值：exact={calibration['binary']['exact']:.2%}, relaxed={calibration['binary']['relaxed']:.2%}。",'',
           '|Checkpoint|严格首字exact|简繁归一relaxed|完整输出exact|GT可识别子集exact|子集n|',
           '|---|---:|---:|---:|---:|---:|']
    for r in results:
        v=r['gt_recognizable_exact'];formatted=f'{v:.2%}' if v is not None else '—'
        lines.append(f"|{r['variant']}|{r['exact']:.2%}|{r['relaxed']:.2%}|{r['full_output_exact']:.2%}|{formatted}|{r['gt_recognizable_exact_n']}|")
    for metric in ('exact','relaxed'):
        lines+=['','## 分书家 '+metric,'', '|Checkpoint|'+'|'.join(names[w] for w in range(8))+'|整体平均|8人等权|', '|---|'+'---:|'*10]
        for r in results:lines.append('|'+r['variant']+'|'+'|'.join(f"{r['by_writer'][str(w)][metric]:.2%}" for w in range(8))+f"|{r[metric]:.2%}|{r['macro8_'+metric]:.2%}|")
    lines+=['','## GT分书家参考','', '|书家|原GT exact|原GT relaxed|二值GT exact|二值GT relaxed|','|---|---:|---:|---:|---:|']
    for w in range(8):
        a=calibration['raw']['by_writer'][str(w)];b=calibration['binary']['by_writer'][str(w)]
        lines.append(f"|{names[w]}|{a['exact']:.2%}|{a['relaxed']:.2%}|{b['exact']:.2%}|{b['relaxed']:.2%}|")
    lines+=['','OCR自身不能可靠识别的草法不能据此判错；OCR升高也不能证明书家身份或草法保真，应结合DINO与人工面板。',
            '本结果为RapidOCR PP-OCRv4线路，不冒充此前PaddleOCR-VL或server-rec分数。']
    (OUT/'OCR_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    sys.stdout.reconfigure(encoding='utf-8');OUT.mkdir(exist_ok=True)
    with open(ROOT/'image_index_local.csv',encoding='utf-8-sig',newline='') as f:allrows=list(csv.DictReader(f))
    rows=[r for r in allrows if r['variant']=='base20k'];assert len(rows)==200
    variants=list(dict.fromkeys(r['variant'] for r in allrows));assert len(variants)==15
    normalizer=OpenCC('t2s')
    engine=RapidOCR(intra_op_num_threads=4,inter_op_num_threads=1,det_use_cuda=False,cls_use_cuda=False,rec_use_cuda=False)
    protocol=dict(model='RapidOCR1.3.24 restored from4090, PP-OCRv4 det/rec + mobile_v2 cls',
                  provenance=json.loads((RUNTIME/'MODEL_PROVENANCE.json').read_text(encoding='utf-8')),
                  device='CPU',intra_threads=4,padding='40% each side, matches historical helper',
                  output='historical first Unicode char of concatenated detector/recognizer text',
                  normalization='OpenCC0.1.7 t2s',ocr_input='image only, no label/STD/writer hint',
                  samples_per_variant=200,variants=15,created_utc=datetime.now(timezone.utc).isoformat())
    save(OUT/'protocol.json',protocol)
    journal=OUT/'predictions.jsonl';done={}
    if journal.exists():
        for line in journal.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r=json.loads(line);done[r['group'],r['img_id']]=r
    log=open(journal,'a',encoding='utf-8',buffering=1);began=time.monotonic()
    def recognize(group,paths):
        records=[]
        for row,path in zip(rows,paths):
            key=(group,row['img_id'])
            if key in done:rec=done[key]
            else:
                with Image.open(path) as image:im=image.convert('RGB')
                size=int(max(im.size)*1.8);padded=Image.new('RGB',(size,size),'white')
                padded.paste(im,((size-im.width)//2,(size-im.height)//2))
                result,_=engine(np.asarray(padded));texts=[x[1] for x in result] if result else []
                full=''.join(texts);prediction=full[:1] or '?';label=row['character']
                rec=dict(group=group,img_id=row['img_id'],writer_id=int(row['writer_id']),writer=row['writer'].strip(),
                         script_id=int(row['script_id']),script=row['script'],character=label,prediction=prediction,
                         raw_text=full,segments=texts,confidences=[float(x[2]) for x in result] if result else [],
                         exact=prediction==label,relaxed=normalizer.convert(prediction)==normalizer.convert(label),
                         full_output_exact=full.strip()==label,empty=not bool(full),multi_char=len(full.strip())>1)
                log.write(json.dumps(rec,ensure_ascii=False)+'\n');done[key]=rec
                if len(done)%50==0:
                    state=dict(state='recognizing',group=group,done=len(done),total=3400,
                               seconds=time.monotonic()-began)
                    save(OUT/'status.json',state);print(json.dumps(state),flush=True)
            records.append(rec)
        return records
    gt_raw=recognize('GT_raw',[r['gt_raw'] for r in rows]);gt_binary=recognize('GT_binary',[r['gt_binary'] for r in rows])
    calibration=dict(raw=stats(gt_raw,gt_raw),binary=stats(gt_binary,gt_binary))
    save(OUT/'gt_calibration.json',calibration)
    print('GT '+json.dumps({k:{x:v[x] for x in ['n','exact','relaxed','empty']} for k,v in calibration.items()}),flush=True)
    summaries=[]
    for name in variants:
        records=recognize(name,[str(ROOT/'eval/samples'/name/(r['img_id']+'.png')) for r in rows])
        summary=dict(variant=name,**stats(records,gt_binary));summaries.append(summary)
        report(summaries,rows,calibration,protocol)
        print(json.dumps({k:summary[k] for k in ['variant','n','exact','relaxed','gt_recognizable_exact']},ensure_ascii=False),flush=True)
    log.close();assert len(done)==3400
    save(OUT/'status.json',dict(state='complete',variants=15,predictions=3000,GT=400,records=3400,
                              seconds=time.monotonic()-began,completed_utc=datetime.now(timezone.utc).isoformat()))


if __name__=='__main__':
    try:main()
    except BaseException as error:
        OUT.mkdir(exist_ok=True);save(OUT/'status.json',dict(state='failed',error=repr(error)));raise
