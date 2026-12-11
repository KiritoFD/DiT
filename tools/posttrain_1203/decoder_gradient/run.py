"""Fixed training-batch decoder-gradient sensitivity; never writes model weights."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKL


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def image_l1(decoded, target):
    return ((decoded.float() + 1) / 2 - target).abs().mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True, type=Path)
    args = parser.parse_args()
    spec_path = args.spec.resolve(strict=True)
    spec = read_json(spec_path)
    out = spec_path.parent
    result_path = out / 'result.json'
    if result_path.exists():
        raise FileExistsError(result_path)
    root = Path(spec['root']).resolve(strict=True)
    os.chdir(root)
    sys.path.insert(0, str(root))
    from src.eval.metrics import skel_iou
    from src.eval.metrics_ink import ink_iou
    from src.unet.io import diffusion, load
    from src.utils.std_soft_glyph import StdSoftGlyphStore

    audit = read_json(out / 'audit.json')
    assert audit['state'] == 'passed_cpu_identity' and audit['selected'] == 16
    assert audit['eval200_overlap'] == audit['fixed28_overlap'] == 0
    assert not spec['accepted_model'] and not spec['independent_holdout']
    assert spec['save_weights'] is False and spec['batch'] == len(spec['rows']) == 16
    assert all(row['script'] != '草' for row in spec['rows'])
    assert spec['microbatch'] == 2 and spec['image_l1_weight'] == .01
    assert spec['time_bins'] == [[.1, .3], [.3, .7], [.7, .9]]
    assert spec['virtual_arms'] == ['fm', 'l1', 'combined']
    assert spec['relative_parameter_step'] == 1e-6
    lock = (root / 'assets/flux-full/pipeline.lock').open('r+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert torch.cuda.device_count() == 1 and '3090' in torch.cuda.get_device_name(0)
    compute_pids = subprocess.run(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True).stdout.strip()
    gpu_state = subprocess.run(
        ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True).stdout.strip()
    utilization, memory = (int(value.strip()) for value in gpu_state.split(','))
    assert not compute_pids and utilization == 0 and memory <= 100, (
        f'Refuse non-idle RTX3090: pids={compute_pids!r}, gpu={gpu_state!r}')
    numerical_protocol = dict(
        precision='float32 gradients and scores', tf32=False, autocast=False,
        reason='Resolve the sealed 1e-6 equal-L2 virtual parameter step',
        compilation='Eager fixed16 forwards; no throughput objective or training-code change',
        condition='eval mode, condition_dropped=True; same z0/noise/t/STD/writer/script',
        loss='mean raw decoder RGB [unclamped] L1 versus paired PNG [0,1]',
        score='raw RGB L1; clipped [0,1] ink/geometry; mean per-image ratios',
        unused_parameters='materialize structurally unused gradients as explicit zeros',
        weights_saved=False, accepted_model=False)
    write_json(out / 'numerical_protocol.json', numerical_protocol)
    for entry in spec['inputs']:
        path = Path(entry['path'])
        assert path.stat().st_size == entry['size']
        if 'sha256' in entry:
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256']
    parent = Path(spec['parent_checkpoint'])
    marker = read_json(parent.with_suffix('.pt.done'))
    completed = read_json(parent.parent.parent / 'completion.json')
    assert marker == spec['parent_marker'] and marker['atomic'] and marker['step'] == 100000
    assert parent.stat().st_size == marker['size'] and completed['stopped'] is False
    assert completed['step'] == completed['requested'] == 100000
    assert Path(completed['checkpoint']).resolve() == parent.resolve()
    assert completed['checkpoint_sha256'] == marker['sha256']
    cfg = spec['parent_config']
    study = root / 'assets/flux-full/posttrain_1203'
    eval_identity = read_json(study / 'eval_100k/complete.json')['identity']
    eval_path = Path(eval_identity['source_csv'])
    with eval_path.open(encoding='utf-8-sig', newline='') as stream:
        eval_ids = {int(row['img_id']) for row in csv.DictReader(stream)}
    review_ids = {int(row['img_id']) for row in read_json(
        study / 'literal_ocr_candidates_manifest.json')['rows']}
    predictions = {}
    with (study / 'literal_ocr_pilot_144/results/predictions.csv').open(
            encoding='utf-8-sig', newline='') as stream:
        for item in csv.DictReader(stream):
            if item['stage'] == 'target' and item['view'] == 'gray':
                predictions[int(item['img_id'])] = item
    selected_ids = {int(row['img_id']) for row in spec['rows']}
    assert len(eval_ids) == 200 and len(selected_ids) == 16
    assert not selected_ids & eval_ids and not selected_ids & review_ids
    assert len(predictions) == 144
    for row in spec['rows']:
        prediction = predictions[int(row['img_id'])]
        assert prediction['literal_ocr'] == row['character'] == row['ocr_literal']
        assert float(prediction['confidence']) == row['ocr_confidence'] >= .9
    with Path(cfg['data_csv']).open(encoding='utf-8-sig', newline='') as stream:
        train = list(csv.DictReader(stream))
    counts = Counter(int(row['img_id']) for row in train)
    wm = {int(k): int(v) for k, v in read_json(Path(cfg['callig_remap_json'])).items()}
    sm = {int(k): int(v) for k, v in read_json(Path(cfg['font_remap_json'])).items()}
    store = StdSoftGlyphStore(cfg['std_soft_root'], is_train=False, strict=True,
                             preload=False, eval_sigma=cfg['std_soft_eval_sigma'])
    rows = spec['rows']
    store.assert_coverage([tuple(row['std_key']) for row in rows])
    rgb, glyphs, latents = [], [], {}
    for row in rows:
        actual = train[row['csv_row_index']]
        assert counts[int(row['img_id'])] == 1
        assert int(actual['img_id']) == int(row['img_id'])
        assert all(row[key] == value for key, value in actual.items())
        assert row['std_key'] == [int(actual['script_id']), actual['character']]
        assert row['literal_codepoints'] == [f'U+{ord(c):04X}' for c in actual['character']]
        assert wm[int(actual['calligrapher_id'])] == row['writer_id'] < cfg['num_writers']
        assert sm[int(actual['script_id'])] == row['model_script_id'] < cfg['num_scripts']
        with Image.open(actual['image_path']) as image:
            assert image.format == 'PNG' and image.size == (256, 256)
            assert Path(actual['image_path']).name == row['basename']
            rgb.append(np.asarray(image.convert('RGB'), dtype=np.float32) / 255)
        glyphs.append(store.get(*row['std_key']))
    latent_hits = Counter()
    selected_shards = {}
    for path in sorted(Path(cfg['latent_shards_dir']).glob('shard_*.npz')):
        with np.load(path, allow_pickle=False) as shard:
            ids, names = shard['img_ids'], shard['names']
            for row in rows:
                matches = np.flatnonzero(ids == int(row['img_id']))
                if len(matches):
                    assert len(matches) == 1
                    index = int(matches[0])
                    assert str(path) == row['latent_shard'] and index == row['latent_offset']
                    assert str(names[index]) == row['basename']
                    latent_hits[int(row['img_id'])] += 1
                    selected_shards.setdefault(path, []).append((row, index))
            if path in selected_shards:
                array = shard['latents']
                for row, index in selected_shards[path]:
                    latents[int(row['img_id'])] = array[index].astype(np.float32)
    assert all(latent_hits[int(row['img_id'])] == 1 for row in rows)
    latent_array = np.stack([latents[int(row['img_id'])] for row in rows])
    assert latent_array.shape == (16, 4, 32, 32) and np.isfinite(latent_array).all()
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(spec['seed'])
    torch.cuda.reset_peak_memory_stats()
    assert torch.cuda.device_count() == 1 and '3090' in torch.cuda.get_device_name(0)
    rgb = np.stack(rgb)
    z = torch.from_numpy(latent_array).cuda().to(memory_format=torch.channels_last)
    gt = torch.from_numpy(rgb.transpose(0, 3, 1, 2).copy()).cuda().to(memory_format=torch.channels_last)
    glyph = torch.stack(glyphs).cuda().to(memory_format=torch.channels_last)
    writer = torch.tensor([row['writer_id'] for row in rows], device='cuda')
    script = torch.tensor([row['model_script_id'] for row in rows], device='cuda')
    raw, loaded_cfg, checkpoint = load(parent, device='cuda', use_ema=False)
    assert checkpoint['train_steps'] == 100000 and checkpoint['matrix_identity'] == spec['parent_identity']
    loaded_values = json.loads(json.dumps(asdict(loaded_cfg)))
    assert all(loaded_values[key] == cfg[key] for key in (
        'architecture', 'channels', 'num_res_blocks', 'style_matrix_repr', 'style_matrix_injection',
        'num_writers', 'num_scripts', 'vae_path', 'vae_scaling_factor', 'vae_shift_factor'))
    del checkpoint
    raw.eval().float().to(memory_format=torch.channels_last)
    vae = AutoencoderKL.from_pretrained(cfg['vae_path'], local_files_only=True)
    vae.float().cuda().eval().requires_grad_(False).to(memory_format=torch.channels_last)
    params = [p for p in raw.parameters() if p.requires_grad]
    baseline = [p.detach().cpu().clone() for p in params]
    parameter_norm = torch.stack([p.detach().square().sum() for p in params]).sum().sqrt()
    step_length = parameter_norm * spec['relative_parameter_step']
    process = diffusion(loaded_cfg)
    rng = torch.Generator(device='cuda').manual_seed(spec['seed'])
    noise = torch.randn(z.shape, generator=rng, device='cuda').to(memory_format=torch.channels_last)
    quantiles = (torch.arange(16, device='cuda', dtype=torch.float32) + .5) / 16
    sf, shift = cfg['vae_scaling_factor'], cfg['vae_shift_factor']
    start = time.monotonic()
    reports = []

    def forward(index, times):
        selection = slice(index, index + spec['microbatch'])
        terms = process.training_losses(raw, z[selection], times[selection],
            noise=noise[selection], return_pred_xstart=True, model_kwargs=dict(
                y_callig=writer[selection], g=glyph[selection], y_script=script[selection],
                condition_dropped=True))
        decoded = vae.decode(terms['pred_xstart'] / sf + shift).sample
        return terms['loss'].mean(), decoded

    def score(times):
        decoded_batches = []
        with torch.no_grad():
            for index in range(0, 16, spec['microbatch']):
                decoded_batches.append(forward(index, times)[1])
            prediction = ((torch.cat(decoded_batches).float() + 1) / 2).cpu().numpy().transpose(0, 2, 3, 1)
        clipped = prediction.clip(0, 1)
        per_row = [dict(img_id=int(row['img_id']), raw_rgb_l1=float(np.abs(p - g).mean()),
            soft_ink_ratio=float((1 - c).mean() / (1 - g).mean()),
            ink_iou=ink_iou(c, g), skel_iou=skel_iou(c, g))
            for row, p, c, g in zip(rows, prediction, clipped, rgb)]
        return dict(mean={key: float(np.mean([r[key] for r in per_row]))
                          for key in ('raw_rgb_l1', 'soft_ink_ratio', 'ink_iou', 'skel_iou')}, rows=per_row)

    for low, high in spec['time_bins']:
        times = low + (high - low) * quantiles
        grads_fm = [torch.zeros_like(p) for p in params]
        grads_l1 = [torch.zeros_like(p) for p in params]
        losses = torch.zeros(2, device='cuda')
        for index in range(0, 16, spec['microbatch']):
            fm, decoded = forward(index, times)
            l1 = image_l1(decoded, gt[index:index + spec['microbatch']])
            scale = spec['microbatch'] / 16
            gf = torch.autograd.grad(fm * scale, params, retain_graph=True,
                                     allow_unused=True, materialize_grads=True)
            gi = torch.autograd.grad(l1 * spec['image_l1_weight'] * scale, params,
                                     allow_unused=True, materialize_grads=True)
            torch._foreach_add_(grads_fm, gf)
            torch._foreach_add_(grads_l1, gi)
            losses += torch.stack((fm.detach(), l1.detach())) * scale
            del gf, gi, fm, l1, decoded
        norm_fm = torch.stack([g.square().sum() for g in grads_fm]).sum().sqrt()
        norm_l1 = torch.stack([g.square().sum() for g in grads_l1]).sum().sqrt()
        dot = torch.stack([(a * b).sum() for a, b in zip(grads_fm, grads_l1)]).sum()
        values = torch.stack((norm_fm, norm_l1, dot / (norm_fm * norm_l1), norm_l1 / norm_fm,
                              losses[0], losses[1], step_length)).detach().cpu().tolist()
        assert all(np.isfinite(values)) and min(values[:2]) > 0
        reference = score(times)
        virtual = {}
        for arm in spec['virtual_arms']:
            direction = grads_fm if arm == 'fm' else grads_l1
            if arm == 'combined':
                direction = torch._foreach_add(grads_fm, grads_l1)
            norm = torch.stack([g.square().sum() for g in direction]).sum().sqrt()
            with torch.no_grad():
                for p, original, gradient in zip(params, baseline, direction):
                    p.copy_(original)
                    p.add_(gradient * (-step_length / norm))
            updated = score(times)
            virtual[arm] = dict(metrics=updated, delta={key: updated['mean'][key] - value
                for key, value in reference['mean'].items()})
            del direction
        with torch.no_grad():
            for p, original in zip(params, baseline):
                p.copy_(original)
        assert all(torch.equal(p.detach().cpu(), original) for p, original in zip(params, baseline))
        report = dict(time_bin=[low, high], times=times.detach().cpu().tolist(), fm_grad_norm=values[0],
            weighted_l1_grad_norm=values[1], cosine=values[2], weighted_l1_to_fm_norm_ratio=values[3],
            fm_loss=values[4], raw_rgb_l1=values[5], virtual_step_l2=values[6], baseline=reference,
            virtual=virtual, weights_restored_exactly=True)
        reports.append(report)
        print(json.dumps({key: report[key] for key in ('time_bin', 'cosine', 'weighted_l1_to_fm_norm_ratio')},
                         allow_nan=False), flush=True)
        del grads_fm, grads_l1
    torch.cuda.synchronize()
    report = dict(state='completed_diagnostic', observed_at=datetime.now(timezone.utc).isoformat(),
        device=torch.cuda.get_device_name(0), spec=str(spec_path), parent=str(parent), parent_raw=True,
        batch=16, trainable_parameters=sum(p.numel() for p in params), bins=reports,
        seconds=time.monotonic() - start, peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30, weights_restored_exactly=True,
        accepted_model=False, independent_holdout=False, weights_saved=False,
        limitation='Selected training samples; local fixed-zt sensitivity, not sampled quality, '
                   'generalization or evidence that absent movement rules out a loss route')
    write_json(result_path, report)
    print(json.dumps(dict(state=report['state'], output=str(result_path), seconds=report['seconds'],
                          peak_GiB=report['peak_GiB'], accepted_model=False)), flush=True)


if __name__ == '__main__':
    main()
