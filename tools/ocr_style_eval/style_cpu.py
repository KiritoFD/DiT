"""Reuse historical T2 style29 probe on matched all8 checkpoint predictions."""
import json
from pathlib import Path
import time
import csv
import numpy as np
from PIL import Image
from tools.probe_style_separability import feat_style,run,_norm
from tools.writer_specialist.data import TOP,read_csv,save_json

SOURCE=Path('assets/flux_writer20k_20261117/all8_test200_20261121')
OUT=SOURCE/'ocr_style_20261121'


def transfer(gt,generated,y,chars):
    """Supplementary fixed GT-trained ridge probe, character-heldout folds."""
    unique=sorted(set(chars.tolist()));np.random.RandomState(0).shuffle(unique)
    mapping={c:i%5 for i,c in enumerate(unique)}
    folds=np.array([mapping[c] for c in chars]);pred=np.full(len(y),-1)
    for fold in range(5):
        train,test=folds!=fold,folds==fold
        assert set(y[train])==set(range(8))
        x=_norm(gt[train]).astype(np.float64);z=_norm(generated[test]).astype(np.float64)
        targets=np.eye(8)[y[train]]
        weights=np.linalg.solve(x.T@x+.01*np.eye(x.shape[1]),x.T@targets)
        pred[test]=(z@weights).argmax(1)
    assert (pred>=0).all()
    by={str(w):float((pred[y==w]==y[y==w]).mean()) for w in range(8)}
    return dict(accuracy=float((pred==y).mean()),macro8=float(np.mean(list(by.values()))),
                by_writer=by,predictions=pred.tolist())


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=read_csv(TOP/'eval/eval_test200.csv');assert len(rows)==200
    labels=np.array([int(r['calligrapher_id']) for r in rows]);chars=np.array([r['character'] for r in rows])
    names={int(r['calligrapher_id']):r['calligrapher'].strip() for r in rows}
    binary=OUT/'gt_binary';binary.mkdir(exist_ok=True)
    paths=[]
    for r in rows:
        path=binary/(r['img_id']+'.png')
        if not path.exists():
            with Image.open(r['image_path']) as image:
                gray=np.array(image.convert('L'))
            Image.fromarray(np.where(gray>=128,255,0).astype('uint8')).convert('RGB').save(path)
        paths.append(str(path))
    gt=feat_style(paths)
    gt_raw=feat_style([r['image_path'] for r in rows])
    calibration=dict(binary=run(gt,labels,chars,'binary GT / style29'),
                     original=run(gt_raw,labels,chars,'raw GT / style29'),
                     gt_to_gt=transfer(gt,gt,labels,chars))
    save_json(OUT/'gt_calibration.json',calibration)
    variants=json.loads((SOURCE/'all_metrics.json').read_text())['results'];summaries=[]
    began=time.monotonic()
    for arm in variants:
        name=arm['variant'];cache=OUT/(name+'_features.npy')
        if cache.exists():features=np.load(cache)
        else:
            images=[str(SOURCE/'samples'/name/(r['img_id']+'.png')) for r in rows]
            assert all(Path(p).is_file() for p in images)
            features=feat_style(images);np.save(cache,features)
        probe=run(features,labels,chars,name+' / style29')
        cross=transfer(gt,features,labels,chars)
        result=dict(variant=name,n=len(rows),style29_centroid_cv=probe['acc_centroid'],
                    style29_ridge_cv=probe['acc_logreg'],
                    centroid_permutation_mean=probe['perm_mean'],
                    centroid_permutation_std=probe['perm_std'],
                    ridge_gen_over_binary_gt=probe['acc_logreg']/calibration['binary']['acc_logreg'],
                    gt_trained_ridge_accuracy=cross['accuracy'],gt_trained_ridge_macro8=cross['macro8'],
                    gt_trained_ridge_by_writer=cross['by_writer'])
        summaries.append(result)
        save_json(OUT/(name+'_style.json'),dict(summary=result,probe=probe,transfer=cross))
        save_json(OUT/'style_results.json',dict(protocol=dict(feature='historical tools/probe_style_separability.py feat_style,29dim',
                 folds=5,group_by='exact character',seed=0,ridge_lambda=.01,permutations=3,
                 historical_accuracy='mean of fold accuracies, original code acc_logreg is now ridge',
                 transfer='supplementary; train on GT folds, test generated held-out characters',
                 calibration='same200 raw and binary GT',device='CPU',writer_names=names),
                 gt_calibration=calibration,summary=summaries))
        print(json.dumps(result),flush=True)
    with open(OUT/'style_summary.csv','w',encoding='utf-8-sig',newline='') as f:
        flat=[{k:v for k,v in x.items() if k!='gt_trained_ridge_by_writer'} for x in summaries]
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines=['# T2 style29 风格探针：15个checkpoint','',
           '复用旧29维笔画特征、按字符分组5折、相同GT参考值。DINO-S和OCR缺旧权重，未混入其他模型。',
           f"GT（二值）centroid={calibration['binary']['acc_centroid']:.4f}, Ridge={calibration['binary']['acc_logreg']:.4f}; raw GT Ridge={calibration['original']['acc_logreg']:.4f}",
           f"GT→GT固定Ridge参考={calibration['gt_to_gt']['accuracy']:.4f}; 8类名义机会水平12.5%，类别不均衡，另报置换结果。",'',
           '|Checkpoint|T2 centroid|T2 Ridge|Ridge / GT|置换centroid|固定GT→生成Ridge|',
           '|---|---:|---:|---:|---:|---:|']
    for r in summaries:lines.append(f"|{r['variant']}|{r['style29_centroid_cv']:.4f}|{r['style29_ridge_cv']:.4f}|{r['ridge_gen_over_binary_gt']:.4f}|{r['centroid_permutation_mean']:.4f}|{r['gt_trained_ridge_accuracy']:.4f}|")
    lines+=['','T2衡量书家类别在特征中可分，不能单独证明身份正确；GT→生成探针为补充，不是历史T2原指标。',
            '书体与书家分布可能混淆；200张小样本下不以几个百分点变化宣称稳定提升。手工特征不能代替DINO-S或正式识别器。']
    (OUT/'STYLE_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save_json(OUT/'style_status.json',dict(state='complete',variants=len(summaries),seconds=time.monotonic()-began))
    note=f'\nStyle29 historical T2 completed on15x200 existing predictions: {OUT}/STYLE_REPORT.md. Character-heldout5fold plus raw/binaryGT calibration; OCR/PaddleOCR and DINO-S weights absent, not substituted.\n'
    for p in ['training.md','ckpts.md','1027.md','Data.md','Disk.md']:
        with open(p,'a',encoding='utf-8') as f:f.write(note)


if __name__=='__main__':main()
