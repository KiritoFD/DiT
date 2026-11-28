import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from tools.style_matrix.runtime.common import save
from .metrics import bootstrap


def report(out, cache):
    results = [json.loads(p.read_text()) for p in sorted(out.glob('*/result.json'))]
    clean = ~np.asarray(cache['train_overlap'], dtype=bool)
    for result in results:
        per = json.loads((out/f'{result["step"]:07}'/'per_item.json').read_text())
        result['pixel_disjoint'] = dict(n=int(clean.sum()), ema_fm=float(np.asarray(per['fm'])[clean].mean()),
            decoders={kind:{key:float(np.asarray(value)[clean].mean()) for key,value in per[kind].items()}
                      for kind in ('original','s10')})
        save(out/f'{result["step"]:07}'/'result.json',result)
    fields = ['step', 'decoder', 'ema_fm', 'ssim', 'lpips', 'ink_iou', 'skel_f1_tol1', 'width_abs_error', 'ocr_top1']
    with open(out/'results.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for result in results:
            for kind, values in result['decoders'].items():
                row = dict(step=result['step'], decoder=kind, ema_fm=result['ema_fm'])
                row.update({k: values[k] for k in fields[3:-1]})
                row['ocr_top1'] = values['ocr']['top1']
                writer.writerow(row)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    steps = [r['step'] for r in results]
    axes[0,0].plot(steps, [r['ema_fm'] for r in results], marker='o'); axes[0,0].set_title('Held-out EMA FM (decoder-independent)')
    for axis, key in zip((axes[0,1], axes[1,0], axes[1,1]), ('lpips','skel_f1_tol1','ocr')):
        for kind in ('original','s10'):
            values = [r['decoders'][kind][key]['top1'] if key=='ocr' else r['decoders'][kind][key] for r in results]
            axis.plot(steps, values, marker='o', label=kind)
        axis.set_title(key); axis.legend()
    for axis in axes.flat: axis.grid(alpha=.25); axis.set_xlabel('optimizer updates')
    fig.tight_layout(); fig.savefig(out/'curves.png', dpi=160); plt.close(fig)
    latest = results[-1]; folder = out/f'{latest["step"]:07}'
    ids = latest['preview_ids']
    canvas = Image.new('RGB', (640, len(ids)*160+28), 'white'); draw = ImageDraw.Draw(canvas)
    for col,name in enumerate(('STD','GT','Original decoder','S10 decoder')): draw.text((col*160+4,6), name,fill='black')
    for row,i in enumerate(ids):
        g = Image.fromarray((255*(1-cache['glyph'][i,0].numpy())).astype(np.uint8)).convert('RGB')
        images = [g,Image.fromarray(cache['images_u8'][i]),Image.open(folder/f'original_{i:03}.png'),Image.open(folder/f's10_{i:03}.png')]
        for col,im in enumerate(images): canvas.paste(im.resize((160,160)), (col*160,28+row*160))
    canvas.save(out/'latest_decoder_comparison.png')
    changes = []
    for before, after in zip(results[-4:-1], results[-3:]):
        if before['step'] >= after['step']: continue
        a = json.loads((out/f'{before["step"]:07}'/'per_item.json').read_text())
        b = json.loads((out/f'{after["step"]:07}'/'per_item.json').read_text())
        changes.append(dict(start=before['step'], end=after['step'],
            fm_delta=bootstrap(np.asarray(b['fm'])-np.asarray(a['fm'])),
            original_lpips_delta=bootstrap(np.asarray(b['original']['lpips'])-np.asarray(a['original']['lpips'])),
            s10_lpips_delta=bootstrap(np.asarray(b['s10']['lpips'])-np.asarray(a['s10']['lpips']))))
    save(out/'late_changes.json', changes)
    protocol = json.loads((out/'protocol.json').read_text()); identity = json.loads((out/'decoder_identity.json').read_text())
    lines = ['# Top8 S4 checkpoint / decoder 对照', '',
        f"同一固定test200、同一初始噪声；每个checkpoint只采样一次，原版和S10共用同一生成latent。已评步数：{steps}。",
        f"S10固定为{identity['stage']}@{identity['stage_update']}；不是尚未生成的20k最终版。",
        f"S4训练ID重叠0，像素重叠{protocol['train_pixel_overlap']}；S10语料split计数{protocol['s10_split_counts']}（0=train,1=val,2=test）。", '',
        '| step | decoder | EMA FM ↓ | LPIPS ↓ | Ink IoU ↑ | Skeleton F1 ↑ | OCR Top1 ↑ |', '|---|---|---:|---:|---:|---:|---:|']
    for r in results:
        for kind,v in r['decoders'].items():
            lines.append(f"| {r['step']} | {kind} | {r['ema_fm']:.5f} | {v['lpips']:.5f} | {v['ink_iou']:.4f} | {v['skel_f1_tol1']:.4f} | {v['ocr']['top1']:.2f}% |")
    lines += ['', 'decoder差异的配对逐样本bootstrap95%区间见各步result.json；末段checkpoint差异见late_changes.json。区间未做多重比较校正。',
        'Skeleton F1是真实骨架、1px容差；不与旧报告里可能复用Ink-IoU的skel_iou直接混排。',
        'FM直接测生成器；其他指标是端到端图像指标。Writer风格尚未单独量化，不能仅凭训练loss或单一指标宣布整体收敛。', '',
        '![曲线](curves.png)', '', '![最新checkpoint双解码](latest_decoder_comparison.png)']
    (out/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
