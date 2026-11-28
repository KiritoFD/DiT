"""Shared model, global-batch FM, optimizer, EMA and exact resume contract."""
import copy
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.utils.checkpoint
from src.moss_calli.model import NoTextMOSS
from src.moss_calli.weight_loader import BACKBONE_PREFIXES
from src.train.step import build_cosine_scheduler
from src.train.ema import update_ema
from tools.moss_calli.prune_v2.selection import file_sha, tensor_sha


def seed(value=90):
    random.seed(value); np.random.seed(value); torch.manual_seed(value); torch.cuda.manual_seed_all(value)


@torch.no_grad()
def calibrate_s4(model):
    was_training = model.training
    model.eval()
    generator = torch.Generator(device='cuda').manual_seed(12345)
    x = torch.randn(8, 128, 16, 16, device='cuda', generator=generator)
    g = torch.rand(8, 1, 64, 64, device='cuda', generator=generator)
    t = torch.full((8,), .75, device='cuda')
    writer = torch.arange(8, device='cuda')
    script = writer % 3
    reports = [{} for _ in model.style_inj]
    handles = []
    for index, layer in enumerate(model.style_inj):
        def record(module, inputs, output, i=index):
            base = inputs[0].float()
            delta = output.float() - base
            reports[i] = dict(base_rms=base.square().mean().sqrt().item(),
                              delta_rms=delta.square().mean().sqrt().item())
        handles.append(layer.register_forward_hook(record))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        model(x, t, g, writer, script, condition_dropped=True)
    before = [dict(r) for r in reports]
    for layer, report in zip(model.style_inj, before):
        ratio = report['delta_rms'] / max(report['base_rms'], 1e-9)
        if ratio < 1e-10: raise RuntimeError('Dead S4 injection initialization')
        layer.gain.mul_(.1 / ratio)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        conditional = model(x, t, g, writer, script, condition_dropped=True)
        after = [dict(r) for r in reports]
        swapped = model(x, t, g, (writer + 1) % 8, script, condition_dropped=True)
        null = model(x, t, g, torch.full_like(writer, 8), script, condition_dropped=True)
        assert all(r['delta_rms'] == 0 for r in reports), 'Null Writer must be exactly zero'
    for handle in handles: handle.remove()
    model.train(was_training)
    return dict(initialization='I1 tail normal(std=1e-3), bias0; gain target delta/base=.1',
                sites=list(model.style_sites), before=before, after=after,
                gains=[layer.gain.item() for layer in model.style_inj], null_delta_exactly_zero=True,
                swap_rms=(conditional.float()-swapped.float()).square().mean().sqrt().item(),
                null_gap=(conditional.float()-null.float()).square().mean().sqrt().item())


def build(candidate, checkpointing=False, warmup=1500):
    seed()
    model = NoTextMOSS(dim=896, ffn_dim=2432, num_heads=7, num_layers=30,
                       num_writers=8, num_scripts=3, style_sites=(9, 19, 29),
                       drop_all=.05, drop_writer=.08, drop_script=.08)
    for layer in model.style_inj:
        torch.nn.init.normal_(layer.local[-1].weight, std=1e-3)
        torch.nn.init.zeros_(layer.local[-1].bias)
    sd = model.state_dict()
    expected = {k for k in sd if k.startswith(BACKBONE_PREFIXES)}
    pack = torch.load(candidate, map_location='cpu', weights_only=False)
    assert set(pack['state_dict']) == expected
    fresh = hashlib.sha256()
    for k in sorted(set(sd) - expected):
        fresh.update(k.encode()); fresh.update(tensor_sha(sd[k].reshape(-1)).encode())
    sd.update(pack['state_dict'])
    model.load_state_dict(sd, strict=True)
    model.gradient_checkpointing = checkpointing
    model = model.cuda().float().train()
    model.s4_calibration = calibrate_s4(model)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=.02, fused=True)
    scheduler = build_cosine_scheduler(opt, warmup_steps=warmup, total_steps=50000, min_lr_ratio=.1)
    return model, ema, opt, scheduler, fresh.hexdigest()


def gradient_groups(raw):
    prefixes = dict(backbone=BACKBONE_PREFIXES, glyph=('glyph.', 'glyph_content.'),
                    writer=('style_rep.table.', 'style_rep.project.', 'style_rep.local.'),
                    injection=('style_inj.',), script=('script.',))
    report = {}
    for name, group in prefixes.items():
        terms = [p.grad.detach().float().square().sum() for n, p in raw.named_parameters()
                 if n.startswith(group) and p.grad is not None]
        report[name] = torch.stack(terms).sum().sqrt().item() if terms else 0.
    return report


def update(raw, compiled, ema, opt, scheduler, data, ids, step, micro, diagnostics=False):
    torch.cuda.synchronize()
    started = time.monotonic()
    opt.zero_grad(set_to_none=True)
    z0, g, writer, script = data.fetch(ids, step)
    # Same ordering as the original S4 runtime: t, noise, all/writer/script drops.
    t = torch.randn(512, device='cuda').sigmoid()
    noise = torch.randn_like(z0)
    all_drop = torch.rand(512, device='cuda') < .05
    wd = all_drop | (torch.rand(512, device='cuda') < .08)
    sd = all_drop | (torch.rand(512, device='cuda') < .08)
    writer = torch.where(wd, 8, writer)
    script = torch.where(sd, 3, script)
    zt = (1 - t[:, None, None, None]) * z0 + t[:, None, None, None] * noise
    target = noise - z0
    draw_sha = hashlib.sha256(torch.get_rng_state().numpy().tobytes()
                              + torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()
    losses = []
    for start in range(0, 512, micro):
        part = slice(start, start + micro)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            prediction = compiled(zt[part], t[part], g[part], writer[part], script[part], condition_dropped=True)
            loss = (prediction.float() - target[part]).square().flatten(1).mean(1).sum() / 512
        loss.backward()
        losses.append(loss.detach())
    total_loss = torch.stack(losses).sum()
    if not torch.isfinite(total_loss):
        raise RuntimeError(f'Nonfinite FM loss at step {step + 1}')
    gradients = gradient_groups(raw) if diagnostics else None
    norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), 1., error_if_nonfinite=True)
    opt.step(); scheduler.step(); update_ema(ema, raw, .999)
    torch.cuda.synchronize()
    result = dict(step=step + 1, fm_loss=total_loss.item(), seconds=time.monotonic() - started,
                  lr=opt.param_groups[0]['lr'], gradient_norm=norm.item(),
                  allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
                  batch=512, microbatch=micro,
                  random_state_after_draws_sha256=draw_sha,
                  data_ids_sha256=hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest())
    if gradients is not None:
        result['gradients'] = gradients
        if step >= 9 and not all(v > 0 and np.isfinite(v) for v in gradients.values()):
            raise RuntimeError(f'Dead or invalid condition gradient: {gradients}')
    return result


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'].cpu()); torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def save_checkpoint(path, raw, ema, opt, scheduler, step, config):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(dict(raw=raw.state_dict(), ema=ema.state_dict(), optimizer=opt.state_dict(),
                    scheduler=scheduler.state_dict(), step=step, rng=rng_state(), config=config,
                    sampler=dict(epoch=step // 1000, batch_cursor=step % 1000),
                    horizon=50000, ema_decay=.999), temporary)
    temporary.replace(path)


def load_checkpoint(path, raw, ema, opt, scheduler, config):
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert state['config'] == config
    raw.load_state_dict(state['raw'], strict=True)
    ema.load_state_dict(state['ema'], strict=True)
    opt.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
    assert scheduler.last_epoch == state['step']
    restore_rng(state['rng'])
    return state['step']


@torch.no_grad()
def validate(ema, data, micro):
    # Independent local generators leave the training RNG streams untouched.
    saved = rng_state()
    seed(20261117)
    squared = []
    for start in range(0, len(data.valid), micro):
        ids = data.valid[start:start + micro]
        z0, g, w, s = data.fetch(ids, 0, augment=False)
        t = torch.randn(len(ids), device='cuda').sigmoid()
        noise = torch.randn_like(z0)
        zt = z0 * (1 - t[:, None, None, None]) + noise * t[:, None, None, None]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = ema(zt, t, g, w, s, condition_dropped=True)
        squared.append((pred.float() - (noise - z0)).square().flatten(1).mean(1).cpu())
    values = torch.cat(squared)
    restore_rng(saved)
    return dict(ema_fm_mean=values.mean().item(), per_sample_std=values.std().item(), n=len(values),
                note='Fixed prune_valid FM only; not OCR/structure/writer generation quality')
