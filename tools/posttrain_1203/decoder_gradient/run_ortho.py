"""Fixed training-batch decoder-gradient & ink-mass orthogonal aesthetic sensitivity; never writes model weights."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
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
import torch.nn.functional as F
from diffusers import AutoencoderKL

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from tools.posttrain_1203.supervision.losses import (  # noqa: E402
    anisotropic_coherence_crisp_loss,
    decoded_to_ink,
    project_mass_neutral_pcgrad,
    radon_cdf_swd_loss,
)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def image_l1(decoded, target):
    return ((decoded.float() + 1) / 2 - target).abs().mean()


def _cosine(a, b, eps=1e-12):
    dot = torch.stack([(x * y).sum() for x, y in zip(a, b)]).sum()
    na = torch.stack([x.square().sum() for x in a]).sum().sqrt()
    nb = torch.stack([y.square().sum() for y in b]).sum().sqrt()
    return float((dot / (na * nb + eps)).item())


def _flat_cos(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> float:
    va = a.reshape(-1)
    vb = b.reshape(-1)
    return float((torch.dot(va, vb) / (va.norm() * vb.norm() + eps)).item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True, type=Path)
    parser.add_argument('--out-name', default='result_ortho.json')
    args = parser.parse_args()
    spec_path = args.spec.resolve(strict=True)
    spec = read_json(spec_path)
    out = spec_path.parent
    result_path = out / args.out_name
    if result_path.exists():
        raise FileExistsError(result_path)
    root = Path(spec['root']).resolve(strict=True)
    os.chdir(root)
    sys.path.insert(0, str(root))
    from src.eval.metrics import _skeletonize, skel_iou
    from src.eval.metrics_ink import ink_iou
    from src.unet.io import diffusion, load
    from src.utils.std_soft_glyph import StdSoftGlyphStore
    from tools.posttrain_1203.analysis.tolerant_skeleton import skeleton_metrics

    audit = read_json(out / 'audit.json')
    assert audit['state'] == 'passed_cpu_identity' and audit['selected'] == 16
    assert audit['eval200_overlap'] == audit['fixed28_overlap'] == 0
    assert not spec['accepted_model'] and not spec['independent_holdout']
    assert spec['save_weights'] is False and spec['batch'] == len(spec['rows']) == 16
    assert all(row['script'] != '草' for row in spec['rows'])
    assert spec['microbatch'] == 2 and spec['image_l1_weight'] == .01
    assert spec['time_bins'] == [[.1, .3], [.3, .7], [.7, .9]]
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
    selected_ids = {int(row['img_id']) for row in spec['rows']}
    assert len(eval_ids) == 200 and len(selected_ids) == 16
    assert not selected_ids & eval_ids and not selected_ids & review_ids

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
        assert wm[int(actual['calligrapher_id'])] == row['writer_id'] < cfg['num_writers']
        assert sm[int(actual['script_id'])] == row['model_script_id'] < cfg['num_scripts']
        with Image.open(actual['image_path']) as image:
            assert image.format == 'PNG' and image.size == (256, 256)
            rgb.append(np.asarray(image.convert('RGB'), dtype=np.float32) / 255)
        glyphs.append(store.get(*row['std_key']))

    selected_shards = {}
    for path in sorted(Path(cfg['latent_shards_dir']).glob('shard_*.npz')):
        with np.load(path, allow_pickle=False) as shard:
            ids = shard['img_ids']
            for row in rows:
                matches = np.flatnonzero(ids == int(row['img_id']))
                if len(matches):
                    selected_shards.setdefault(path, []).append((row, int(matches[0])))
            if path in selected_shards:
                array = shard['latents']
                for row, index in selected_shards[path]:
                    latents[int(row['img_id'])] = array[index].astype(np.float32)

    latent_array = np.stack([latents[int(row['img_id'])] for row in rows])
    assert latent_array.shape == (16, 4, 32, 32) and np.isfinite(latent_array).all()

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(spec['seed'])
    torch.cuda.reset_peak_memory_stats()

    rgb = np.stack(rgb)
    gt_skels = [_skeletonize(g.mean(axis=-1) < 0.5) for g in rgb]
    z = torch.from_numpy(latent_array).cuda().to(memory_format=torch.channels_last)
    gt = torch.from_numpy(rgb.transpose(0, 3, 1, 2).copy()).cuda().to(memory_format=torch.channels_last)
    gt_ink_all = (1.0 - gt.mean(dim=1, keepdim=True)).clamp(0.0, 1.0)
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
    aes_weights = dict(swd=10.0, coh=1.0, crisp=0.1, max_norm_ratio=0.25, combined_ortho_rel=0.25)

    start = time.monotonic()
    reports = []

    def forward_unet(index, times):
        sel = slice(index, index + spec['microbatch'])
        terms = process.training_losses(
            raw, z[sel], times[sel], noise=noise[sel], return_pred_xstart=True,
            model_kwargs=dict(y_callig=writer[sel], g=glyph[sel], y_script=script[sel],
                              condition_dropped=True))
        return sel, terms['loss'].mean(), terms['pred_xstart']

    def score(times):
        decoded_batches = []
        swd_vals, coh_vals, crisp_vals = [], [], []
        with torch.no_grad():
            for index in range(0, 16, spec['microbatch']):
                sel, _, z0_hat = forward_unet(index, times)
                dec = vae.decode(z0_hat / sf + shift).sample
                decoded_batches.append(dec)
                ink_p = decoded_to_ink(dec)
                swd_vals.append(float(radon_cdf_swd_loss(ink_p, gt_ink_all[sel]).item()))
                lc, lk = anisotropic_coherence_crisp_loss(ink_p, ink_guide=gt_ink_all[sel])
                coh_vals.append(float(lc.item()))
                crisp_vals.append(float(lk.item()))
            prediction = ((torch.cat(decoded_batches).float() + 1) / 2).cpu().numpy().transpose(0, 2, 3, 1)
        clipped = prediction.clip(0, 1)
        per_row = []
        for row, p, c, g, gs in zip(rows, prediction, clipped, rgb, gt_skels):
            ps = _skeletonize(c.mean(axis=-1) < 0.5)
            t2 = skeleton_metrics(ps, gs, 2)['f1']
            t4 = skeleton_metrics(ps, gs, 4)['f1']
            per_row.append(dict(
                img_id=int(row['img_id']),
                raw_rgb_l1=float(np.abs(p - g).mean()),
                soft_ink_ratio=float((1 - c).mean() / (1 - g).mean()),
                ink_iou=ink_iou(c, g),
                skel_iou=skel_iou(c, g),
                tol2_skel_f1=float(t2),
                tol4_skel_f1=float(t4),
            ))
        mean = {key: float(np.mean([r[key] for r in per_row]))
                for key in ('raw_rgb_l1', 'soft_ink_ratio', 'ink_iou', 'skel_iou', 'tol2_skel_f1', 'tol4_skel_f1')}
        mean['radon_cdf_swd'] = float(np.mean(swd_vals))
        mean['loss_coherent'] = float(np.mean(coh_vals))
        mean['loss_crisp'] = float(np.mean(crisp_vals))
        return dict(mean=mean, rows=per_row)

    for low, high in spec['time_bins']:
        times = low + (high - low) * quantiles
        grads_fm = [torch.zeros_like(p) for p in params]
        grads_l1 = [torch.zeros_like(p) for p in params]
        grads_aes_raw = [torch.zeros_like(p) for p in params]
        grads_aes_ortho = [torch.zeros_like(p) for p in params]

        lat_cos_raw_mass, lat_cos_out_mass = [], []
        lat_cos_raw_fm, lat_cos_out_fm = [], []
        losses_acc = torch.zeros(5, device='cuda')  # fm, l1, swd, coh, crisp

        for index in range(0, 16, spec['microbatch']):
            sel, fm, z0_hat = forward_unet(index, times)
            scale = spec['microbatch'] / 16.0

            # Latent-space gradients w.r.t. z0_hat
            z0_det = z0_hat.detach().requires_grad_(True)
            x_t = process._interp(z[sel], noise[sel], times[sel])
            v_pred_det = (x_t - z0_det) / times[sel].view(-1, 1, 1, 1)
            fm_det = F.mse_loss(v_pred_det, noise[sel] - z[sel])
            g_fm_z0 = torch.autograd.grad(fm_det, z0_det, retain_graph=True)[0]

            dec_det = vae.decode(z0_det / sf + shift).sample
            l1_det = image_l1(dec_det, gt[sel])
            g_l1_z0 = torch.autograd.grad(l1_det * spec['image_l1_weight'], z0_det, retain_graph=True)[0]

            ink_pred = decoded_to_ink(dec_det)
            mass_sum = ink_pred.sum()
            g_mass_z0 = torch.autograd.grad(mass_sum, z0_det, retain_graph=True)[0]

            l_swd = radon_cdf_swd_loss(ink_pred, gt_ink_all[sel])
            l_coh, l_crisp = anisotropic_coherence_crisp_loss(ink_pred, ink_guide=gt_ink_all[sel])
            l_aes = (aes_weights['swd'] * l_swd + aes_weights['coh'] * l_coh + aes_weights['crisp'] * l_crisp)
            g_aes_z0 = torch.autograd.grad(l_aes, z0_det)[0]

            g_out_z0 = project_mass_neutral_pcgrad(
                g_aes_z0, g_mass_z0, g_fm_z0, max_norm_ratio=aes_weights['max_norm_ratio'])

            for b in range(g_aes_z0.shape[0]):
                lat_cos_raw_mass.append(_flat_cos(g_aes_z0[b], g_mass_z0[b]))
                lat_cos_out_mass.append(_flat_cos(g_out_z0[b], g_mass_z0[b]))
                lat_cos_raw_fm.append(_flat_cos(g_aes_z0[b], g_fm_z0[b]))
                lat_cos_out_fm.append(_flat_cos(g_out_z0[b], g_fm_z0[b]))

            gf = torch.autograd.grad(fm * scale, params, retain_graph=True,
                                     allow_unused=True, materialize_grads=True)
            gi = torch.autograd.grad(z0_hat, params, grad_outputs=g_l1_z0 * scale, retain_graph=True,
                                     allow_unused=True, materialize_grads=True)
            ga_raw = torch.autograd.grad(z0_hat, params, grad_outputs=g_aes_z0 * scale, retain_graph=True,
                                         allow_unused=True, materialize_grads=True)
            ga_ortho = torch.autograd.grad(z0_hat, params, grad_outputs=g_out_z0 * scale, retain_graph=False,
                                           allow_unused=True, materialize_grads=True)

            torch._foreach_add_(grads_fm, gf)
            torch._foreach_add_(grads_l1, gi)
            torch._foreach_add_(grads_aes_raw, ga_raw)
            torch._foreach_add_(grads_aes_ortho, ga_ortho)

            losses_acc += torch.stack((fm.detach(), l1_det.detach(), l_swd.detach(),
                                       l_coh.detach(), l_crisp.detach())) * scale
            del gf, gi, ga_raw, ga_ortho, fm, fm_det, l1_det, l_swd, l_coh, l_crisp, l_aes
            del dec_det, z0_hat, z0_det, g_fm_z0, g_l1_z0, g_mass_z0, g_aes_z0, g_out_z0

        def _norm(glist):
            return float(torch.stack([g.square().sum() for g in glist]).sum().sqrt().item())

        n_fm = _norm(grads_fm)
        n_l1 = _norm(grads_l1)
        n_aes_raw = _norm(grads_aes_raw)
        n_aes_ortho = _norm(grads_aes_ortho)

        reference = score(times)
        virtual = {}
        arms = {
            'fm': grads_fm,
            'l1': grads_l1,
            'aes_raw': grads_aes_raw,
            'aes_ortho': grads_aes_ortho,
            'combined_l1': torch._foreach_add(grads_fm, grads_l1),
            'combined_ortho': torch._foreach_add(
                grads_fm,
                [g * (aes_weights['combined_ortho_rel'] * n_fm / (n_aes_ortho + 1e-12))
                 for g in grads_aes_ortho],
            ),
        }
        for arm_name, direction in arms.items():
            norm = torch.stack([g.square().sum() for g in direction]).sum().sqrt()
            with torch.no_grad():
                for p, original, gradient in zip(params, baseline, direction):
                    p.copy_(original)
                    p.add_(gradient * (-step_length / norm))
            updated = score(times)
            virtual[arm_name] = dict(
                metrics=updated['mean'],
                delta={key: updated['mean'][key] - value for key, value in reference['mean'].items()},
            )

        with torch.no_grad():
            for p, original in zip(params, baseline):
                p.copy_(original)
        assert all(torch.equal(p.detach().cpu(), original) for p, original in zip(params, baseline))

        report = dict(
            time_bin=[low, high],
            times=times.detach().cpu().tolist(),
            losses=dict(
                fm=float(losses_acc[0].item()),
                raw_rgb_l1=float(losses_acc[1].item()),
                radon_cdf_swd=float(losses_acc[2].item()),
                loss_coherent=float(losses_acc[3].item()),
                loss_crisp=float(losses_acc[4].item()),
            ),
            latent_orthogonality=dict(
                cos_aes_raw_vs_mass_mean=float(np.mean(lat_cos_raw_mass)),
                cos_aes_raw_vs_mass_abs_max=float(np.max(np.abs(lat_cos_raw_mass))),
                cos_aes_out_vs_mass_mean=float(np.mean(lat_cos_out_mass)),
                cos_aes_out_vs_mass_abs_max=float(np.max(np.abs(lat_cos_out_mass))),
                cos_aes_raw_vs_fm_mean=float(np.mean(lat_cos_raw_fm)),
                cos_aes_out_vs_fm_mean=float(np.mean(lat_cos_out_fm)),
            ),
            param_grad_stats=dict(
                fm_norm=n_fm,
                l1_norm=n_l1,
                aes_raw_norm=n_aes_raw,
                aes_ortho_norm=n_aes_ortho,
                aes_ortho_to_fm_ratio=n_aes_ortho / (n_fm + 1e-12),
                cos_fm_l1=_cosine(grads_fm, grads_l1),
                cos_fm_aes_raw=_cosine(grads_fm, grads_aes_raw),
                cos_fm_aes_ortho=_cosine(grads_fm, grads_aes_ortho),
            ),
            virtual_step_l2=float(step_length.item()),
            baseline=reference['mean'],
            virtual=virtual,
            weights_restored_exactly=True,
        )
        reports.append(report)
        print(json.dumps(dict(
            time_bin=[low, high],
            lat_cos_raw_mass=report['latent_orthogonality']['cos_aes_raw_vs_mass_mean'],
            lat_cos_out_mass_max=report['latent_orthogonality']['cos_aes_out_vs_mass_abs_max'],
            cos_fm_l1=report['param_grad_stats']['cos_fm_l1'],
            cos_fm_aes_ortho=report['param_grad_stats']['cos_fm_aes_ortho'],
            d_ink_l1=virtual['l1']['delta']['soft_ink_ratio'],
            d_ink_raw=virtual['aes_raw']['delta']['soft_ink_ratio'],
            d_ink_ortho=virtual['aes_ortho']['delta']['soft_ink_ratio'],
            d_swd_ortho=virtual['aes_ortho']['delta']['radon_cdf_swd'],
            d_tol4_ortho=virtual['aes_ortho']['delta']['tol4_skel_f1'],
        ), allow_nan=False), flush=True)
        del grads_fm, grads_l1, grads_aes_raw, grads_aes_ortho, arms

    torch.cuda.synchronize()
    output_doc = dict(
        state='completed_ortho_diagnostic',
        observed_at=datetime.now(timezone.utc).isoformat(),
        device=torch.cuda.get_device_name(0),
        spec=str(spec_path),
        parent=str(parent),
        parent_raw=True,
        batch=16,
        trainable_parameters=sum(p.numel() for p in params),
        aes_weights=aes_weights,
        bins=reports,
        seconds=time.monotonic() - start,
        peak_GiB=torch.cuda.max_memory_allocated() / 2 ** 30,
        peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2 ** 30,
        weights_restored_exactly=True,
        accepted_model=False,
        independent_holdout=False,
        weights_saved=False,
        limitation='Selected training samples; local fixed-zt sensitivity, not sampled quality or generalization',
    )
    write_json(result_path, output_doc)
    print(json.dumps(dict(state=output_doc['state'], output=str(result_path),
                          seconds=output_doc['seconds'], peak_GiB=output_doc['peak_GiB']),
                     allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
