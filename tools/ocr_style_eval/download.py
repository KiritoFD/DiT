"""Resumable native SFTP downloads of eval images and two selected checkpoints."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import csv
import faulthandler
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import tarfile
import threading
import time
import zipfile

ROOT=Path('G:/GitHub/DiT/assets/remote96_eval_20261121')
SELECTED={'flux_w6_0750','flux_w6_1000'}
LOCK=threading.Lock()
STATES={}


def save(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)


def paths(item):
    target=(ROOT/item['local']).resolve()
    assert target.is_relative_to(ROOT.resolve())
    return target,target.with_suffix(target.suffix+'.part')


def verify(path,item):
    assert path.stat().st_size==item['size'],str(path)+' size mismatch'
    if item['kind']=='native':
        with zipfile.ZipFile(path) as z:
            assert any(x.endswith('/data.pkl') or x=='data.pkl' for x in z.namelist())


def extract_images(archive):
    marker=ROOT/'images_verified.json'
    if marker.exists():return
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar.getmembers():
            resolved=(ROOT/member.name).resolve()
            assert resolved.is_relative_to(ROOT.resolve()),member.name
            assert not member.issym() and not member.islnk(),member.name
        tar.extractall(ROOT,filter='data')
    pred=list((ROOT/'eval/samples').glob('*/*.png'))
    raw=list((ROOT/'eval/gt_raw').glob('*.png'));binary=list((ROOT/'eval/gt_binary').glob('*.png'))
    variants={p.parent.name for p in pred}
    assert len(pred)==3000 and len(raw)==len(binary)==200 and len(variants)==15
    with open(ROOT/'image_index.csv',encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==3000
    for row in rows:
        for key in ['prediction','gt_raw','gt_binary']:
            p=(ROOT/row[key]).resolve();assert p.is_relative_to(ROOT.resolve()) and p.is_file()
            row[key]=str(p)
    with open(ROOT/'image_index_local.csv','w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save(marker,dict(predictions=3000,gt_raw=200,gt_binary=200,variants=15,
                    verified_utc=datetime.now(timezone.utc).isoformat()))


def worker(item):
    key=item.get('variant','eval_images');target,partial=paths(item)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        verify(target,item)
        if item['kind']=='archive':extract_images(target)
        with LOCK:STATES[key]=dict(state='verified',local=str(target),size=item['size'])
        return
    job=ROOT/'transfer_logs'/key;job.mkdir(parents=True,exist_ok=True)
    batch=job/'reget.txt'
    batch.write_text(f'reget "{item["remote"]}" "{partial.as_posix()}"\nbye\n',encoding='utf-8')
    for attempt in range(1,41):
        with LOCK:STATES[key]=dict(state='downloading',attempt=attempt,local=str(target),size=item['size'])
        if partial.exists() and partial.stat().st_size>item['size']:raise RuntimeError(str(partial)+' oversized')
        if not partial.exists() or partial.stat().st_size!=item['size']:
            cmd=['sftp','-q','-B','131072','-R','64','-o','BatchMode=yes','-o','ConnectTimeout=20',
                 '-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3','-b',str(batch),'96']
            with open(job/'sftp.log','a',encoding='utf-8') as log:
                log.write(f'\nattempt {attempt} {datetime.now(timezone.utc).isoformat()}\n');log.flush()
                result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,
                         creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            success=result.returncode==0
        else:success=True
        if success and partial.exists() and partial.stat().st_size==item['size']:
            verify(partial,item);partial.replace(target)
            if item['kind']=='archive':
                with LOCK:STATES[key]['state']='extracting'
                extract_images(target)
            with LOCK:STATES[key]=dict(state='verified',local=str(target),size=item['size'])
            print(f'VERIFIED {key} {item["size"]}',flush=True)
            return
        with LOCK:STATES[key]['state']='retrying'
        time.sleep(min(30,attempt*2))
    raise RuntimeError(f'{key} transfer failed after40 attempts, partial retained for resume')


def downloaded(items):
    total=0
    for item in items:
        target,part=paths(item)
        p=target if target.exists() else part
        if p.exists():total+=min(p.stat().st_size,item['size'])
    return total


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    trace=open(ROOT/'thread_trace.log','a',buffering=1)
    faulthandler.dump_traceback_later(30,repeat=True,file=trace)
    manifest=json.loads((ROOT/'download_manifest.json').read_text(encoding='utf-8'))
    items=[x for x in manifest['files'] if x['kind']=='archive' or x.get('variant') in SELECTED]
    assert len(items)==3
    manifest['files']=items;manifest['selected_checkpoints']=sorted(SELECTED)
    save(ROOT/'selected_manifest.json',manifest)
    began=time.monotonic();initial=downloaded(items);history=deque(maxlen=31)
    save(ROOT/'download_pid.json',dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat()))
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(worker,item) for item in items]
        while True:
            try:
                now=time.monotonic();got=downloaded(items);history.append((now,got))
            except BaseException as error:
                save(ROOT/'download_status.json',dict(state='monitor_error',error=repr(error)))
                raise
            if len(history)>1:rate=max(0.,(got-history[0][1])/(now-history[0][0]))
            else:rate=0.
            with LOCK:states=json.loads(json.dumps(STATES))
            total=sum(x['size'] for x in items)
            save(ROOT/'download_status.json',dict(state='downloading',pid=os.getpid(),
                 downloaded_bytes=got,total_bytes=total,progress=got/total,
                 rate_bytes_per_s=rate,average_new_bytes_per_s=(got-initial)/max(now-began,1),
                 eta_seconds=(total-got)/rate if rate>0 else None,
                 elapsed_seconds=now-began,files=states,
                 updated_utc=datetime.now(timezone.utc).isoformat()))
            if all(f.done() for f in futures):break
            time.sleep(2)
        for f in futures:f.result()
    for item in items:verify(paths(item)[0],item)
    assert (ROOT/'images_verified.json').exists()
    save(ROOT/'download_status.json',dict(state='complete',downloaded_bytes=sum(x['size'] for x in items),
         total_bytes=sum(x['size'] for x in items),checkpoint_count=2,predictions=3000,
         gt_raw=200,gt_binary=200,elapsed_seconds=time.monotonic()-began,
         completed_utc=datetime.now(timezone.utc).isoformat(),files=STATES))
    (ROOT/'README.md').write_text('''# 本地评测资产

- eval/samples：15个checkpoint×200张预测图，共3000张。
- eval/gt_raw、eval/gt_binary：各200张，书家/字符/书体标签在image_index_local.csv。
- checkpoints/flux_w6_1000.pt：全8人整体SSIM最高的checkpoint。
- checkpoints/flux_w6_0750.pt：全8人整体LPIPS最低的checkpoint。
- checkpoints为原始完整native文件，包含模型/EMA/优化器/随机状态。没有改写权重。
- reports保存SSIM、LPIPS和手工T2的协议及明细。新OCR/DINO评测尚未运行。
- selected_manifest.json记录原始远端路径和精确文件大小；download_status.json为实际完成状态。

路径索引已经改为本机绝对路径。图片标签按img_id严格配对。
''',encoding='utf-8')
    print('ALL COMPLETE',flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        save(ROOT/'download_status.json',dict(state='failed',error=repr(error),files=STATES,
             updated_utc=datetime.now(timezone.utc).isoformat()))
        raise
