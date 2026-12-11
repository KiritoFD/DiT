"""Top8 VAE endpoints and direct fixed-zt condition probes, on 3090 only."""
import csv
import fcntl
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from diffusers import AutoencoderKL
from src.eval.metrics import frag_ratio, skel_iou, ssim
from src.eval.metrics_ink import ink_iou
from src.unet.io import load
from src.utils.std_soft_glyph import StdSoftGlyphStore

ROOT = Path('/root/Workspace/DiT')
BASE = ROOT / 'assets/flux-full'
OUT = BASE / 'posttrain_1203/diagnosis'
PARENT = BASE / 'runs/S4_top8_flux_full_100k/checkpoints/0100000.pt'


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def pixels(path):
    with Image.open(path) as image:
        return np.array(image.convert('RGB').resize((256, 256)), dtype=np.float32)/255


def scores(pred, gt):
    return dict(ssim=ssim(pred, gt), ink_iou=ink_iou(pred, gt),
                skel_iou=skel_iou(pred, gt), frag_ratio=frag_ratio(pred, gt),
                soft_ink_ratio=float((1-pred).mean()/max((1-gt).mean(), 1e-6)))


def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (BASE/'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert '3090' in torch.cuda.get_device_name(0)
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = True
    train = read_csv(BASE/'train_weighted_50k.csv')
    evaluation = read_csv(ROOT/'assets/remote96_eval_20261121/eval/eval_test200.csv')
    selected = [19, 191]
    slots = sorted({(r['calligrapher'], r['script']) for r in evaluation})
    for slot in slots:
        candidates = [i for i, r in enumerate(evaluation) if (r['calligrapher'], r['script']) == slot]
        selected.extend(i for i in candidates[:2] if i not in selected)
    rows = [evaluation[i] for i in selected]
    model, cfg, checkpoint = load(PARENT, 'cuda', use_ema=True)
    model.requires_grad_(False).to(memory_format=torch.channels_last)
    del checkpoint
    vae = AutoencoderKL.from_pretrained(cfg.vae_path, local_files_only=True).cuda().eval().requires_grad_(False)
    sf, shift = cfg.vae_scaling_factor, cfg.vae_shift_factor
    store = StdSoftGlyphStore(cfg.std_soft_root, preload=False, eval_sigma=cfg.std_soft_eval_sigma)
    wm = {int(k): v for k, v in json.loads(Path(cfg.callig_remap_json).read_text()).items()}
    sm = {int(k): v for k, v in json.loads(Path(cfg.font_remap_json).read_text()).items()}
    rgb = np.stack([pixels(r['image_path']) for r in rows])
    x = torch.from_numpy(rgb.transpose(0, 3, 1, 2).copy()).cuda()*2-1
    glyph = torch.stack([store.get(int(r['script_id']), r['character']) for r in rows]).cuda()
    writer = torch.tensor([wm[int(r['calligrapher_id'])] for r in rows], device='cuda')
    script = torch.tensor([sm[int(r['script_id'])] for r in rows], device='cuda')
    legal = {s: sorted({wm[int(r['calligrapher_id'])] for r in train if sm[int(r['script_id'])] == s}) for s in set(script.tolist())}
    wrong = torch.tensor([next((v for v in legal[int(s)] if v != int(w)), cfg.num_writers) for s, w in zip(script.tolist(), writer.tolist())], device='cuda')
    with torch.inference_mode():
        z = torch.cat([(vae.encode(v).latent_dist.mode()-shift)*sf for v in x.split(4)])
        rec = torch.cat([vae.decode(v/sf+shift).sample for v in z.split(4)])
        reconstructed = ((rec.clamp(-1, 1)+1)/2).cpu().numpy().transpose(0, 2, 3, 1)
        noise = torch.randn(z.shape, generator=torch.Generator(device='cuda').manual_seed(1203), device='cuda')
        shifted = torch.zeros_like(glyph)
        shifted[:, :, :, 2:] = glyph[:, :, :, :-2]
        probes = []
        for time in (.1, .25, .4, .6, .8, .95):
            t = torch.full((len(z),), time, device='cuda')
            zt, target = (1-time)*z+time*noise, noise-z
            with torch.autocast('cuda', dtype=torch.bfloat16):
                correct = model(zt, t*1000, writer, g=glyph, y_script=script, condition_dropped=True).float()
                incorrect = model(zt, t*1000, wrong, g=glyph, y_script=script, condition_dropped=True).float()
                null = model(zt, t*1000, torch.full_like(writer, cfg.num_writers), g=glyph, y_script=script, condition_dropped=True).float()
                moved = model(zt, t*1000, writer, g=shifted, y_script=script, condition_dropped=True).float()
            values = [(v-target).square().flatten(1).mean(1).cpu().tolist() for v in (correct, incorrect, null, moved)]
            probes.append(dict(t=time, correct=values[0], wrong=values[1], null=values[2], shifted_std=values[3]))
        hard = [r for r in train if r['calligrapher']=='欧阳询' and r['character'] in ('乘', '冠') and r['script']=='楷']
        wanted = {int(r['img_id']): r for r in hard}
        cache_rows = []
        for shard in sorted(Path(cfg.latent_shards_dir).glob('shard_*.npz')):
            with np.load(shard, allow_pickle=False) as data:
                indices = [i for i, iid in enumerate(data['img_ids']) if int(iid) in wanted]
                if not indices:
                    continue
                latent = torch.from_numpy(data['latents'][indices].astype(np.float32)).cuda()
                dec = torch.cat([vae.decode(v/sf+shift).sample for v in latent.split(4)])
                images = ((dec.clamp(-1, 1)+1)/2).cpu().numpy().transpose(0, 2, 3, 1)
                for k, index in enumerate(indices):
                    row = wanted[int(data['img_ids'][index])]
                    assert str(data['names'][index]) == Path(row['image_path']).name
                    cache_rows.append(dict(img_id=int(row['img_id']), character=row['character'], **scores(images[k], pixels(row['image_path']))))
        assert len(cache_rows) == len(hard)
    records = []
    poster = Image.new('RGB', (1000, (len(rows)+1)*205), 'white')
    draw = ImageDraw.Draw(poster)
    for col, name in enumerate(('GT', 'STD', 'VAE roundtrip', '100k generated', 'row / support')):
        draw.text((col*200+5, 8), name, fill='black')
    counts = Counter((r['calligrapher'], r['script'], r['character']) for r in train)
    folder = BASE/'cpu_eval_continue/0100000/eval_samples_ctrl/step0100000/eval200fix'
    for j, (index, row) in enumerate(zip(selected, rows)):
        generated = pixels(folder/f'g{index}.png')
        saved_gt = pixels(folder/f'gt{index}.png')
        assert np.max(np.abs(saved_gt-rgb[j])) <= 1/255+.000001
        support = counts[(row['calligrapher'], row['script'], row['character'])]
        records.append(dict(idx=index, img_id=int(row['img_id']), character=row['character'], writer=row['calligrapher'], support=support, roundtrip=scores(reconstructed[j], rgb[j]), generated=scores(generated, rgb[j])))
        std = 1-glyph[j, 0].cpu().numpy()
        for col, image in enumerate((rgb[j], np.repeat(std[:, :, None], 3, 2), reconstructed[j], generated)):
            tile = Image.fromarray((image*255).clip(0, 255).astype(np.uint8)).resize((196, 196))
            poster.paste(tile, (col*200, (j+1)*205))
        draw.text((805, (j+1)*205+12), f'idx={index} support={support}', fill='black')
    poster.save(OUT/'endpoint_panel.png')
    report = dict(checkpoint=str(PARENT), device=torch.cuda.get_device_name(0), sf=sf, shift=shift, contract='z=(raw-shift)*sf; decode(z/sf+shift); direct fixed-zt probes', rows=records, train_cached_roundtrip=cache_rows, fixed_zt_probes=probes, limitations='selected diagnostic panel, not independent test or training effect')
    (OUT/'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(state='completed', rows=len(rows), train_cached_rows=len(cache_rows), hard_cases=records[:2], output=str(OUT)), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
