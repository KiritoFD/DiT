"""Short-warmup 1k A/B/C pilot; all other S4 budgets remain matched."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from .data import Data, PRUNE
from .engine import build, seed, update, save_checkpoint, load_checkpoint, validate
from tools.moss_calli.prune_v2.selection import file_sha, save_json


@torch.no_grad()
def sample(ema, data, run):
    from diffusers import AutoencoderKLFlux2
    from src.moss_calli.vae_contract import decode_moss
    picked = []
    for writer in range(8):
        choices = [i for i in data.valid if data.writers[i] == writer]
        picked.extend(choices[:2])
    save_json(run / 'sample_ids.json', [int(i) for i in picked])
    vae = AutoencoderKLFlux2.from_pretrained('pretrained_models/moss_image_base_minimal',
                                             subfolder='vae', torch_dtype=torch.float32).cuda().eval()
    vae.requires_grad_(False)
    generator = torch.Generator(device='cuda').manual_seed(20261118)
    initial = torch.randn(len(picked), 128, 16, 16, generator=generator, device='cuda')
    frames = []
    for begin in range(0, len(picked), 8):
        ids = picked[begin:begin + 8]
        _, g, w, s = data.fetch(ids, 0, augment=False)
        x = initial[begin:begin + len(ids)].clone()
        times = torch.linspace(1, 0, 51, device='cuda')
        for i in range(50):
            t1, t2 = times[i].expand(len(ids)), times[i + 1].expand(len(ids))
            dt = times[i + 1] - times[i]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                a = ema(x, t1, g, w, s, condition_dropped=True)
                b = ema(x + dt * a.float(), t2, g, w, s, condition_dropped=True)
            x = x + dt * (a.float() + b.float()) / 2
        image = ((decode_moss(vae, x).clamp(-1, 1) + 1) * 127.5).byte().cpu().permute(0, 2, 3, 1).numpy()
        frames.extend(image)
    folder = run / 'samples'
    folder.mkdir(exist_ok=True)
    for i, pixels in enumerate(frames):
        Image.fromarray(pixels).save(folder / f'{i:02}.png')
    del vae
    torch.cuda.empty_cache()


def train(args, candidate, selected, data):
    run = args.out / candidate
    run.mkdir(parents=True, exist_ok=True)
    if (run / 'DONE.json').exists() and json.loads((run / 'DONE.json').read_text())['steps'] >= args.steps:
        return
    source = PRUNE / candidate / 'dense.pt'
    config = dict(candidate=candidate, source_sha256=file_sha(source), data_sha256=file_sha(args.data / 'READY.json'),
        batch=512, microbatch=selected['microbatch'], checkpointing=selected['checkpointing'],
        compile=True, seed=90, warmup=args.warmup, lr=6e-5, horizon=50000, weight_decay=.02, ema=.999,
        pair_fraction=.30, std='strong', drop_all=.05, drop_writer=.08, drop_script=.08,
        style_sites=[9, 19, 29], style_initialization='S4 normal1e-3 + gain calibration .1',
        recipe='S4 warmup1500 full-budget recovery from the original pruned C weights')
    raw, ema, opt, scheduler, fresh = build(source, config['checkpointing'], config['warmup'])
    save_json(run / 'initialization.json', dict(fresh_condition_sha256=fresh,
        full_parameters=sum(p.numel() for p in raw.parameters()), config=config,
        s4_calibration=raw.s4_calibration, resumed_from=str(args.resume_from) if args.resume_from else None))
    checkpoint = run / 'checkpoint.pt'
    pointer = run / 'RESUME.json'
    latest = run / json.loads(pointer.read_text())['path'] if pointer.exists() else checkpoint
    resume = latest if latest.exists() else args.resume_from
    start = load_checkpoint(resume, raw, ema, opt, scheduler, config) if resume else 0
    if start >= args.steps and (run / 'DONE.json').exists():
        return
    compiled = torch.compile(raw, dynamic=False)
    if not start:
        seed()
    batches = data.batches(start)
    records = [json.loads(s) for s in (run / 'training.jsonl').read_text().splitlines()] if (run / 'training.jsonl').exists() else []
    committed = [r for r in records if r['step'] <= start]
    if len(committed) != len(records):
        with open(run / 'uncommitted_attempts.jsonl', 'a') as rejected:
            for r in records:
                if r['step'] > start: rejected.write(json.dumps(r) + '\n')
        (run / 'training.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in committed))
    records = committed
    wall = time.monotonic()
    with open(run / 'training.jsonl', 'a', buffering=1) as log:
        for step in range(start, args.steps):
            torch.cuda.reset_peak_memory_stats()
            record = update(raw, compiled, ema, opt, scheduler, data, next(batches), step,
                            config['microbatch'], diagnostics=step in (0, 1, 9) or (step + 1) % 100 == 0)
            records.append(record)
            log.write(json.dumps(record) + '\n')
            if step < 10 or (step + 1) % 25 == 0:
                print(f'[train {candidate}] {json.dumps(record)}', flush=True)
            if ((step + 1) % 1000 == 0 or step + 1 == args.steps
                    or step + 1 == start + 100):
                destination = (run / f'{step + 1:07}.pt'
                               if args.steps > 1000 and (step + 1) % 5000 == 0 else checkpoint)
                save_checkpoint(destination, raw, ema, opt, scheduler, step + 1, config)
                save_json(pointer, dict(path=destination.name, step=step + 1))
                if destination != checkpoint:
                    for old in sorted(run.glob('???????.pt'))[:-1]:
                        old.unlink()
    assert file_sha(source) == config['source_sha256']
    save_json(run / 'validation.json', dict(raw=validate(raw.eval(), data, config['microbatch']),
                                            ema=validate(ema, data, config['microbatch'])))
    steady = records[min(20, len(records) // 2):]
    mean = sum(r['seconds'] for r in steady) / len(steady)
    save_json(run / 'SUMMARY.json', dict(steps=args.steps, finalization_wall_seconds=time.monotonic() - wall,
        summed_update_seconds=sum(r['seconds'] for r in records),
        steady_seconds=mean, estimated_5k_hours=mean * 5000 / 3600,
        allocated_peak=max(r['allocated'] for r in records), reserved_peak=max(r['reserved'] for r in records),
        fresh_condition_sha256=fresh, source_unchanged=True, config=config))
    del compiled, raw, opt, scheduler
    torch.cuda.empty_cache()
    sample(ema, data, run)
    save_json(run / 'DONE.json', dict(steps=args.steps, validation='validation.json', samples=16))
    del ema
    torch.cuda.empty_cache()


def summarize(root, data, steps):
    results = {n: json.loads((root / n / 'SUMMARY.json').read_text()) for n in 'ABC'}
    assert len({r['fresh_condition_sha256'] for r in results.values()}) == 1
    streams = {n: [json.loads(s) for s in (root / n / 'training.jsonl').read_text().splitlines()] for n in 'ABC'}
    for i in range(steps):
        assert len({streams[n][i]['data_ids_sha256'] for n in 'ABC'}) == 1
        assert len({streams[n][i]['random_state_after_draws_sha256'] for n in 'ABC'}) == 1
    save_json(root / 'STREAM_ALIGNMENT.json', dict(steps=steps, matched_data_rng_and_conditions=True))
    ids = json.loads((root / 'A/sample_ids.json').read_text())
    canvas = Image.new('RGB', (5 * 160, len(ids) * 160 + 28), 'white')
    draw = ImageDraw.Draw(canvas)
    for j, name in enumerate(('STD', 'GT', 'A EMA', 'B EMA', 'C EMA')):
        draw.text((j * 160 + 5, 7), name, fill='black')
    for row, idx in enumerate(ids):
        gi = data.glyph_ids[idx]
        std = Image.fromarray(255 - data.eval_glyph[gi, 0].numpy()).convert('RGB')
        images = [std, Image.open(data.rows[idx]['image_path']).convert('RGB')]
        images += [Image.open(root / n / 'samples' / f'{row:02}.png').convert('RGB') for n in 'ABC']
        for col, im in enumerate(images):
            canvas.paste(im.resize((160, 160)), (col * 160, 28 + row * 160))
    canvas.save(root / 'comparison.png')
    lines = [f'# MOSS Top8 A/B/C {steps}-step pilot', '',
             'User override: no warmup, peak LR6e-5, cosine horizon50k; effective batch512. C is chosen by user instruction, not by a claim of superiority in this short pilot.', '',
             '| Candidate | sec/update | 5k hours (estimated) | allocated GiB | raw valid FM | EMA valid FM |',
             '|---|---:|---:|---:|---:|---:|']
    for n, r in results.items():
        v = json.loads((root / n / 'validation.json').read_text())
        lines.append(f"| {n} | {r['steady_seconds']:.3f} | {r['estimated_5k_hours']:.2f} | {r['allocated_peak']/2**30:.2f} | {v['raw']['ema_fm_mean']:.5f} | {v['ema']['ema_fm_mean']:.5f} |")
    lines += ['', f'All {steps} global batches and random-state hashes match across A/B/C; fresh conditions have the same hash.',
              'Validation uses all1024 prune_valid samples. FM and16 paired generation previews are early diagnostics, not the full OCR/structure/writer ranking.',
              '', '![Shared samples](comparison.png)']
    (root / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--warmup', type=int, default=1500)
    p.add_argument('--candidates', default='ABC')
    p.add_argument('--resume-from', type=Path)
    args = p.parse_args()
    if args.steps > 1000 and args.warmup != 1500:
        raise ValueError('Full-budget recovery requires the verified S4 warmup1500 recipe')
    torch.set_num_threads(8); torch.backends.cudnn.benchmark = True
    if (args.steps == 50000 and args.resume_from and
            args.resume_from.parent.parent.name == 'trial_100_w0_large'):
        trial_root = args.resume_from.parent.parent
        for name in 'ABC':
            if not (trial_root / name / 'raw_samples/ids.json').exists():
                subprocess.run([sys.executable, 'moss_raw100_preview.py', '--candidate', name], check=True)
    args.out.mkdir(parents=True, exist_ok=True)
    paths = list(Path(__file__).parent.glob('*.py')) + [Path(p) for p in (
        'src/moss_calli/model.py', 'src/moss_calli/conditions.py', 'src/moss_calli/vae_contract.py',
        'src/unet/style/representations.py', 'src/utils/std_shape_aug.py', 'src/train/pair_rank.py',
        'src/train/step.py', 'src/train/ema.py', 'tools/u100_pretrain/precompute_bank.py')]
    save_json(args.out / 'code_manifest.json', {str(p): file_sha(p) for p in paths})
    for p in paths:
        relative = Path('recovery') / p.name if p.parent.name == 'recovery' else p
        dest = args.out / 'executed_code' / relative
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, dest)
    selected = json.loads((args.calibration / 'SELECTED.json').read_text())
    assert selected.get('compile_measured'), 'Compiled batch calibration must complete first'
    data = Data(args.data)
    for candidate in args.candidates:
        train(args, candidate, selected, data)
    if args.candidates == 'ABC': summarize(args.out, data, args.steps)


if __name__ == '__main__':
    main()
