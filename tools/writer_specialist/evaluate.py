"""Fixed-seed Heun50 panels, real morphology, writer-swap FM and exact isolation."""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from src.unet.io import load,diffusion
from tools.klein_posttrain.imgops import ssim_pair
from .data import ROOT,BASE,BANK,TOP,SF,SHIFT,read_csv,save_json,load_vae,image
from .metrics import morphology
from .model import WriterModel,verify_isolation


def load_model(path=None):
    original,cfg,_=load(str(BASE),'cuda')
    cfg.vae_path='pretrained_models/sd-vae-ft-ema'
    if path is None:return original,cfg
    ck=torch.load(path,map_location='cpu',weights_only=False)
    model=WriterModel(original,ck['writer'],ck['content']).cuda()
    model.load_adapter(ck['ema'])
    return model.eval(),cfg


@torch.no_grad()
def writer_swap(model,data,writer,out):
    ids=data.split[str(writer)]['valid']
    correct=[];wrong=[]
    rng=torch.Generator(device='cuda').manual_seed(17090)
    model.eval()
    for start in range(0,len(ids),16):
        z,g,w,s,_=data.batch(ids[start:start+16])
        for _ in range(4):
            noise=torch.randn(z.shape,device='cuda',generator=rng)
            t=torch.randn((len(z),),device='cuda',generator=rng).sigmoid()
            zt=(1-t[:,None,None,None])*z+t[:,None,None,None]*noise
            with torch.autocast('cuda',dtype=torch.bfloat16):
                a=model(zt,t*1000,w,g=g,y_script=s,condition_dropped=True).float()
                # All seven wrong writer IDs, not one arbitrary comparator.
                risks=[]
                for other in range(8):
                    if other==writer:continue
                    b=model(zt,t*1000,torch.full_like(w,other),g=g,y_script=s,condition_dropped=True).float()
                    risks.append((b-(noise-z)).square().mean((1,2,3)))
            correct.extend((a-(noise-z)).square().mean((1,2,3)).cpu().tolist())
            wrong.extend(torch.stack(risks).mean(0).cpu().tolist())
    diff=np.array(wrong)-np.array(correct)
    result=dict(n_images=len(ids),draws_per_image=4,wrong_ids='all 7 non-target IDs',
                correct_fm=float(np.mean(correct)),wrong_fm=float(np.mean(wrong)),
                wrong_minus_correct=float(diff.mean()),paired_std=float(diff.std()),
                positive_fraction=float((diff>0).mean()))
    save_json(Path(out)/'writer_swap.json',result)


@torch.no_grad()
def render(model,cfg,rows,out,vae,batch=16):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    keys=json.loads((BANK/'glyph_keys.json').read_text())
    lookup={(int(s),c):i for i,(s,c) in enumerate(keys)}
    glyph=np.load(BANK/'eval_glyph.npy',mmap_mode='r')
    process=diffusion(cfg,evaluation=True);stats=[]
    model.eval()
    for start in range(0,len(rows),batch):
        rs=rows[start:start+batch]
        g=torch.from_numpy(np.stack([glyph[lookup[int(r['script_id']),r['character']]] for r in rs])).cuda().float()/255
        w=torch.tensor([int(r['calligrapher_id']) for r in rs],device='cuda')
        s=torch.tensor([{0:0,3:1,8:2}[int(r['script_id'])] for r in rs],device='cuda')
        noise=torch.cat([torch.randn((1,4,32,32),device='cuda',
                  generator=torch.Generator(device='cuda').manual_seed(90+int(r['img_id']))) for r in rs])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=process.ddim_sample_loop(model.forward_with_cfg,noise.shape,x_T=noise,
                       model_kwargs=dict(y_callig=w,y_script=s,g=g,cfg_scale=1.),device='cuda')
        decoded=[]
        for zz in z.split(4):
            with torch.autocast('cuda',dtype=torch.float16):decoded.append(vae.decode(zz.float()/SF+SHIFT).sample.float())
        pix=((torch.cat(decoded).clamp(-1,1)+1)*.5).cpu()
        for j,r in enumerate(rs):
            pred=Image.fromarray((pix[j].permute(1,2,0).numpy()*255).astype('uint8'))
            gt=Image.fromarray(image(r))
            pred.save(out/f"{r['img_id']}.png")
            a=np.array(gt.convert('L'))/255.;b=np.array(pred.convert('L'))/255.
            metric=morphology(a,b)
            metric['ssim']=float(ssim_pair(torch.from_numpy(a).float()[None,None],torch.from_numpy(b).float()[None,None]))
            stats.append(dict(img_id=r['img_id'],writer=int(r['calligrapher_id']),character=r['character'],**metric))
        print(f'eval {out.name} {start+len(rs)}/{len(rows)}',flush=True)
    save_json(out/'metrics.json',stats)
    summary={}
    for writer in sorted(set(r['writer'] for r in stats)):
        subset=[r for r in stats if r['writer']==writer]
        summary[str(writer)]={k:np.mean([r[k] for r in subset],axis=0).tolist()
                              for k in stats[0] if k not in ('img_id','writer','character')}
        summary[str(writer)]['n']=len(subset)
    save_json(out/'summary.json',summary)
    return summary


def poster(rows,columns,out):
    size=192;header=36
    board=Image.new('RGB',(size*(len(columns)+1),header+size*len(rows)),'white')
    d=ImageDraw.Draw(board);d.text((5,10),'GT (ID in row)',fill='black')
    for c,(label,_) in enumerate(columns):d.text(((c+1)*size+5,10),label,fill='black')
    for i,r in enumerate(rows):
        board.paste(Image.fromarray(image(r)).resize((size,size)),(0,header+i*size))
        d.text((2,header+i*size),r['img_id'],fill='red')
        for c,(_,folder) in enumerate(columns):
            p=Path(folder)/f"{r['img_id']}.png"
            if p.exists():board.paste(Image.open(p).convert('RGB').resize((size,size)),((c+1)*size,header+i*size))
    board.save(out)


def milestone(model,cfg,data,writer,stage,step,full=False):
    folder=ROOT/'eval'/stage/f'{step:05d}';folder.mkdir(parents=True,exist_ok=True)
    rows=[data.rows[i] for i in data.split[str(writer)]['valid']]
    vae=load_vae()
    render(model,cfg,rows,folder/'heldout',vae)
    if full:
        writer_swap(model,data,writer,folder)
        render(model,cfg,read_csv(TOP/'eval/eval_test200.csv'),folder/'test200',vae)
        save_json(folder/'isolation.json',verify_isolation(model))
    cols=[('base',ROOT/'eval/base'/f'writer{writer}'),(stage,folder/'heldout')]
    if writer==3:cols.insert(1,('pt_B',ROOT/'eval/pt_B/writer3'))
    poster(rows[:20],cols,folder/'poster.png')
    del vae;torch.cuda.empty_cache()


def baselines(data):
    model,cfg=load_model();vae=load_vae()
    for writer in (3,6):
        rows=[data.rows[i] for i in data.split[str(writer)]['valid']]
        out=ROOT/'eval/base'/f'writer{writer}'
        if not (out/'summary.json').exists():render(model,cfg,rows,out,vae)
    del model;torch.cuda.empty_cache()
    model,cfg,_=load('assets/new8_20261115/runs/pt_B/checkpoints/0035000.pt','cuda')
    rows=[data.rows[i] for i in data.split['3']['valid']]
    out=ROOT/'eval/pt_B/writer3'
    if not (out/'summary.json').exists():render(model,cfg,rows,out,vae)
    del model,vae;torch.cuda.empty_cache()


def final_report():
    """CPU-only aggregation; can be rerun without regenerating samples."""
    from .data import Data
    data=Data();results={}
    for writer,stages in ((3,[('S1',3000),('S2',2500)]),(6,[('H1',3000),('H2',4000)])):
        rows=[data.rows[i] for i in data.split[str(writer)]['valid']]
        columns=[('base',ROOT/'eval/base'/f'writer{writer}')]
        if writer==3:columns.append(('pt_B',ROOT/'eval/pt_B/writer3'))
        for stage,step in stages:
            folder=ROOT/'eval'/stage/f'{step:05d}'
            columns.append((stage,folder/'heldout'))
            completion=ROOT/'runs'/stage/'complete.json'
            results[stage]=dict(complete=completion.exists())
            for key,path in [('heldout',folder/'heldout/summary.json'),('test200',folder/'test200/summary.json'),
                             ('writer_swap',folder/'writer_swap.json'),('isolation',folder/'isolation.json')]:
                results[stage][key]=json.loads(path.read_text()) if path.exists() else None
        poster(rows[:20],columns,ROOT/f'poster_writer{writer}.png')
    save_json(ROOT/'results.json',results)
    status_path=ROOT/'status.json'
    if status_path.exists():
        import subprocess
        status=json.loads(status_path.read_text())
        active=subprocess.run(['pgrep','-f',r'python.*-m tools\.writer_specialist\.train'],
                              capture_output=True).returncode==0
        if status.get('state')=='training' and not active:
            exit_path=ROOT/'queue.exit'
            status.update(state='failed',queue_exit=exit_path.read_text().strip() if exit_path.exists() else 'unknown',
                          reason='training exited before stage queue completed; inspect queue.log')
            save_json(status_path,status)
    lines=['# Writer specialist results','',
           'Protocol: original S4 binary GT threshold128; base30k EMA; Heun50 CFG1; per-image seed90+img_id.',
           'Widths: skeleton EDT diameter; 2px skeleton recall; not OCR/calligraphy validation.','',
           '|Stage|Complete|Heldout SSIM|Ink IoU|Skeleton recall2px|GT / predicted median width|Wrong-correct FM|',
           '|---|---|---|---|---|---|---|']
    for stage,r in results.items():
        if not r['heldout']:lines.append(f'|{stage}|False|pending|||||');continue
        writer='3' if stage.startswith('S') else '6';m=r['heldout'][writer]
        gap=r['writer_swap']['wrong_minus_correct'] if r['writer_swap'] else float('nan')
        lines.append(f"|{stage}|{r['complete']}|{m['ssim']:.5f}|{m['ink_iou']:.5f}|{m['skeleton_recall_2px']:.5f}|{m['gt_width_p10_p50_p90'][1]:.2f} / {m['pred_width_p10_p50_p90'][1]:.2f}|{gap:.5f}|")
    lines+=['','GT binary threshold128; Strong is added only for H1/H2, original binary base used aug=off.',
            'Character-disjoint only relative to this posttraining, not necessarily the base30k.',
            'Connected-component counts are descriptive, not labeled adhesion rates.',
            'Character correctness, cursive forms and aesthetic improvement still require human review.']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Final queue calls this once; preserve distinct partial/final ledger entries.
    import datetime
    signature={stage:r['complete'] for stage,r in results.items()}
    ledger=ROOT/'ledger_reported.json'
    previous=json.loads(ledger.read_text()) if ledger.exists() else None
    if previous!=signature:
        note='\n\n## Writer specialist aggregation '+datetime.datetime.now(datetime.timezone.utc).isoformat()+'\n'
        note+=f'Root {ROOT}; completed stages {signature}. Full metrics REPORT.md/results.json; posters poster_writer3.png and poster_writer6.png. Binary GT threshold128; frozen base30k EMA; original S4 VAE. '
        note+='Character correctness and cursive-form gains remain manual-review items; pending stages are not complete. No original artifacts removed.\n'
        for path in ('training.md','ckpts.md','1027.md','Data.md','Disk.md'):
            with open(path,'a',encoding='utf-8') as f:f.write(note)
        save_json(ledger,signature)


if __name__=='__main__':final_report()
