import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from PIL import Image
from src.unet.io import load, diffusion
from tools.style_matrix.runtime.common import sha, save
from .protocol import ROOT, prepare, load_decoders
from .metrics import Metrics, bootstrap


@torch.no_grad()
def decode_pair(z, base, student, batch=8):
    outputs = {'original': [], 's10': []}
    for start in range(0, len(z), batch):
        raw = z[start:start + batch].cuda().float() / .18215
        with torch.autocast('cuda', dtype=torch.bfloat16):
            outputs['original'].append(base.decode(raw).sample.float().clamp(-1, 1).cpu())
            outputs['s10'].append(student.decode_bw(raw).float().clamp(-1, 1).cpu())
    return {k: torch.cat(v) for k, v in outputs.items()}


@torch.no_grad()
def evaluate_checkpoint(path, out, cache, base, student, metrics):
    started = time.monotonic()
    model, cfg, ck = load(str(path), 'cuda', use_ema=True)
    model = model.to(memory_format=torch.channels_last).eval().requires_grad_(False)
    step = int(ck['train_steps']); del ck
    assert cfg.num_writers == 8 and cfg.num_scripts == 3
    assert cfg.vae_scaling_factor == .18215 and cfg.vae_shift_factor == 0
    process = diffusion(cfg, evaluation=True)
    assert process.num_timesteps == 50 and process.nfe == 100 and process.shift == 1
    folder = out / f'{step:07}'
    folder.mkdir(exist_ok=True)
    latent_path = folder / 'latents.pt'
    fm_values = []
    for start in range(0, len(cache['rows']), 16):
        part = slice(start, start + 16)
        kw = dict(y_callig=cache['writers'][part].cuda(), y_script=cache['scripts'][part].cuda(),
                  g=cache['glyph'][part].cuda(), condition_dropped=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            losses = process.training_losses(model, cache['gt_latents'][part].cuda(), cache['fm_t'][part].cuda(),
                                              kw, noise=cache['fm_noise'][part].cuda())['loss']
        fm_values.extend(losses.cpu().tolist())
    if latent_path.exists():
        z = torch.load(latent_path, map_location='cpu', weights_only=True)
    else:
        generated = []
        for start in range(0, len(cache['rows']), 16):
            part = slice(start, start + 16)
            noise = cache['noise'][part].cuda()
            kw = dict(y_callig=cache['writers'][part].cuda(), y_script=cache['scripts'][part].cuda(),
                      g=cache['glyph'][part].cuda(), cfg_scale=1.)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                value = process.ddim_sample_loop(model.forward_with_cfg, noise.shape, x_T=noise,
                                                 model_kwargs=kw, device='cuda', progress=False)
            if not torch.isfinite(value).all(): raise RuntimeError(f'Nonfinite sampled latent at {step}')
            generated.append(value.cpu().float())
            print(f'[sample] step={step} {min(start+16,len(cache["rows"]))}/{len(cache["rows"])}', flush=True)
        z = torch.cat(generated)
        torch.save(z, latent_path)
    del model
    torch.cuda.empty_cache()
    decoded = decode_pair(z, base, student)
    chars = [r['character'] for r in cache['rows']]
    scores, per_item = {}, {}
    selected = []
    for w in range(8):
        selected += [i for i, r in enumerate(cache['rows']) if int(r['calligrapher_id']) == w][:2]
    for kind, image in decoded.items():
        summary, per, rgb = metrics.score(image, cache['gt'], chars)
        scores[kind], per_item[kind] = summary, per
        for i in selected: Image.fromarray(rgb[i]).save(folder / f'{kind}_{i:03}.png')
    pair_lpips = np.concatenate([metrics.perceptual(decoded['original'][i:i+8], decoded['s10'][i:i+8])
                                for i in range(0, len(z), 8)])
    difference = {k: bootstrap(np.asarray(per_item['s10'][k]) - np.asarray(per_item['original'][k]))
                  for k in ('lpips', 'ssim', 'ink_iou', 'skel_f1_tol1', 'width_abs_error')}
    result = dict(step=step, checkpoint=str(path), checkpoint_sha256=sha(path),
        latent_sha256=sha(latent_path), n=len(z), ema_fm=float(np.mean(fm_values)),
        decoders=scores, s10_minus_original=difference,
        decoder_pair_lpips=float(pair_lpips.mean()),
        decoder_pair_mae=float((decoded['s10']-decoded['original']).abs().mean()),
        seconds=time.monotonic()-started, preview_ids=selected)
    save(folder / 'per_item.json', dict(fm=fm_values, **per_item))
    save(folder / 'result.json', result)
    save(folder / 'COMPLETE.json', dict(step=step, checkpoint_sha256=result['checkpoint_sha256']))
    print('[complete]', json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--s10', type=Path, default=Path('experiments/s10_cali_bw/checkpoints/resume_p3_01500.pt'))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4); torch.backends.cudnn.benchmark = True
    base, student, info = load_decoders(args.s10)
    save(args.out / 'decoder_identity.json', info)
    panel_path = args.out / 'panel.pt'
    cache = torch.load(panel_path, map_location='cpu', weights_only=False) if panel_path.exists() else prepare(args.out, base)
    metrics = Metrics()
    if not (args.out / 'reconstruction.json').exists():
        recon = decode_pair(cache['gt_latents'], base, student)
        controls = {name: metrics.score(image, cache['gt'], [r['character'] for r in cache['rows']])[0]
                    for name, image in recon.items()}
        controls['gt_ocr'] = metrics.score(cache['gt'], cache['gt'], [r['character'] for r in cache['rows']])[0]['ocr']
        save(args.out / 'reconstruction.json', controls)
    checkpoints = ROOT / 'runs/S4_scratch/checkpoints'
    while True:
        pending = [path for path in sorted(checkpoints.glob('*.pt'), reverse=True)
                   if path.with_suffix('.pt.done').exists() and not (args.out/path.stem/'COMPLETE.json').exists()]
        if not pending: break
        for path in pending:
            evaluate_checkpoint(path, args.out, cache, base, student, metrics)
            from .report import report
            report(args.out, cache)
    save(args.out / 'SWEEP_COMPLETE.json', dict(steps=sorted(int(p.parent.name) for p in args.out.glob('*/COMPLETE.json'))))


if __name__ == '__main__':
    main()
