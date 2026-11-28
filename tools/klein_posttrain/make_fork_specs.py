# -*- coding: utf-8 -*-
"""从基座 new8_S4_scratch spec 生成 3 份后训练 fork spec + 队列 plan.json + enhancer.json。

四臂同源: 全部 resume 基座 run 的最新 EMA ckpt（默认 0022500.pt，崩溃前的完整边界），
schedule_restart 重启 LR（peak 1e-5, warmup 200），EMA/优化器状态按仓库先例随 ckpt 完整继承。
A 换 latent 库（latents_klein_a），A0 保留 GT，B 加 perceptual 块。互不串行继承。

在 96 上运行（需要读到基座 run 的 identity.json）:
  python -m tools.klein_posttrain.make_fork_specs --base-spec assets/new8_20261115/new8_S4_scratch.json \
      --base-run assets/new8_20261115/runs/S4_scratch --out assets/klein_posttrain_20261116
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fork_spec(base_spec, base_identity, base_ckpt, *, arm, run_dir, stop, horizon,
              origin, latent_dir, lr, warmup, perceptual=None, train_csv_sha=None):
    config = dict(base_spec['config'])
    config.update(lr=lr, lr_backbone=lr, lr_style_repr=lr, lr_style_inj=lr,
                  output=run_dir)
    if latent_dir:
        config['latent_shards_dir'] = latent_dir
    spec = dict(base_spec)
    spec.update(arm=arm, kind='plain', initialization='source', source=str(base_ckpt),
                config=config)
    spec.pop('joint', None); spec.pop('perceptual', None); spec.pop('partial', None)
    if perceptual:
        spec['perceptual'] = perceptual
    spec['schedule_restart'] = dict(origin=origin, horizon=horizon, warmup=warmup, peak_scale=1.0)
    spec['milestones'] = [origin + k for k in range(2500, stop - origin + 1, 2500)]
    spec['identity'] = dict(study='new8_klein_posttrain', arm=arm, config=config,
                            train_csv_sha256=train_csv_sha or base_identity['train_csv_sha256'],
                            contract=dict(initialization='source', global_batch=config['batch'],
                                          seed=config['seed'], steps=stop))
    spec['continues_identity'] = base_identity
    return spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-spec', default='assets/new8_20261115/new8_S4_scratch.json')
    ap.add_argument('--base-run', default='assets/new8_20261115/runs/S4_scratch')
    ap.add_argument('--base-log', default='logs/new8_S4_scratch.log')
    ap.add_argument('--base-ckpt', default='')
    ap.add_argument('--out', default='assets/klein_posttrain_20261116')
    ap.add_argument('--origin', type=int, default=None, help='fork step; default = latest base ckpt')
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--steps-a', type=int, default=10000)
    ap.add_argument('--steps-b', type=int, default=5000)
    ap.add_argument('--threshold', type=float, default=0.70)
    ap.add_argument('--enh-steps', type=int, default=15000)
    ap.add_argument('--gradient-ratio', type=float, default=0.10)
    ap.add_argument('--vae-override', default='pretrained_models/sd-vae-ft-ema',
                    help='durable repo-root VAE path; base specs may point into /dev/shm')
    a = ap.parse_args()

    base_spec_path = Path(a.base_spec)
    base_spec = json.loads(base_spec_path.read_text())
    base_run = Path(a.base_run)
    base_identity = json.loads((base_run / 'identity.json').read_text())
    if a.vae_override and base_spec['config'].get('vae_path') != a.vae_override:
        print(f"[vae] overriding vae_path {base_spec['config'].get('vae_path')} -> {a.vae_override}")
        base_spec['config']['vae_path'] = a.vae_override

    # fork ckpt: explicit --base-ckpt wins (must carry a valid .done manifest),
    # otherwise the latest verified boundary checkpoint of the base run.
    if a.base_ckpt:
        base_ckpt = Path(a.base_ckpt)
        if not Path(str(base_ckpt) + '.done').exists():
            raise ValueError('--base-ckpt has no .done manifest: ' + str(base_ckpt))
    else:
        ck_dir = base_run / 'checkpoints'
        dones = sorted(ck_dir.glob('*.pt.done'))
        if not dones:
            raise ValueError('no completed checkpoints in ' + str(ck_dir))
        base_ckpt = Path(str(dones[-1])[:-5])
    manifest = json.loads(Path(str(base_ckpt) + '.done').read_text())
    if base_ckpt.stat().st_size != manifest['size'] or sha256(base_ckpt) != manifest['sha256']:
        raise ValueError('base checkpoint failed its .done manifest: ' + str(base_ckpt))
    origin = a.origin if a.origin is not None else int(manifest['step'])
    if a.origin is not None and a.origin != int(manifest['step']):
        raise ValueError(f'--origin {a.origin} != ckpt step {manifest["step"]} -- pass the '
                         'boundary ckpt that matches the requested origin')

    # the fork spec must keep the base identity's data contract: train.csv unchanged
    # since the base run's last (re)launch. The r3 relaunch (2026-11-15 12:22 UTC)
    # replaced train.csv (16,428 -> 16,228 rows, test200 heldout) 25 s before launch
    # and never touched it again, but the spec identity still embeds the r1-era sha.
    # So: if the identity sha mismatches, verify against what the run actually
    # loaded -- the LAST "Dataset contains N images" line of its log must equal the
    # current csv row count. The fork identity records the ACTUAL sha; the ckpt's
    # matrix_identity (stale sha) stays untouched via continues_identity.
    train_csv = base_spec['config']['data_csv']
    csv_sha = sha256(train_csv)
    csv_note = ''
    if csv_sha != base_identity['train_csv_sha256']:
        log = Path(a.base_log)
        if not log.exists():
            raise ValueError(f'identity sha stale and base log missing: {log}')
        counts = [ln.strip() for ln in log.read_text(errors='ignore').splitlines()
                  if 'Dataset contains' in ln]
        if not counts:
            raise ValueError('no "Dataset contains" line in base log')
        import re
        m = re.search(r'Dataset contains ([\d,]+) images', counts[-1])
        if not m:
            raise ValueError('unparseable dataset line: ' + counts[-1])
        loaded = int(m.group(1).replace(',', ''))
        with open(train_csv, encoding='utf-8-sig') as f:
            rows_n = sum(1 for _ in f) - 1
        if loaded != rows_n:
            raise ValueError(f'base run last loaded {loaded} rows but train.csv has {rows_n} '
                             'rows -- the data changed after launch, do NOT fork on this')
        csv_note = (f'identity sha {base_identity["train_csv_sha256"]} is stale (r1-era); '
                    f'base relaunch actually trained on sha {csv_sha} ({rows_n} rows, '
                    f'verified via "{counts[-1]}")')
        print('[sha] ' + csv_note, flush=True)

    root = Path(a.out); (root / 'specs').mkdir(parents=True, exist_ok=True)
    runs = Path('assets/new8_20261115/runs')
    perceptual = dict(manifest=str(root / 'manifest.csv'), image_batch=16, image_micro=8,
                      t_min=0.2, t_max=0.5, ink_weight=1.0, structure_weight=0.5,
                      gradient_ratio=a.gradient_ratio, calibrate_every=500)
    arms = {}
    for arm, stop, horizon, latent_dir in (
            ('pt_A', origin + a.steps_a, a.steps_a, str(root / 'latents_klein_a')),
            ('pt_A0', origin + a.steps_a, a.steps_a, None),
            ('pt_B', origin + a.steps_b, a.steps_b, None)):
        spec = fork_spec(base_spec, base_identity, base_ckpt, arm=arm, run_dir=str(runs / arm),
                         stop=stop, horizon=horizon, origin=origin, latent_dir=latent_dir,
                         lr=a.lr, warmup=a.warmup, train_csv_sha=csv_sha,
                         perceptual=perceptual if arm == 'pt_B' else None)
        path = root / 'specs' / f'{arm}.json'
        path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding='utf-8')
        smoke = fork_spec(base_spec, base_identity, base_ckpt, arm=arm + '_smoke',
                          run_dir=str(root / 'smoke_runs' / f'{arm}_smoke'), stop=origin + 30,
                          horizon=horizon, origin=origin, latent_dir=latent_dir, lr=a.lr,
                          warmup=a.warmup, train_csv_sha=csv_sha,
                          perceptual=perceptual if arm == 'pt_B' else None)
        smoke['milestones'] = []
        spath = root / 'specs' / f'{arm}_smoke.json'
        spath.write_text(json.dumps(smoke, ensure_ascii=False, indent=2), encoding='utf-8')
        arms[arm] = dict(spec=str(path), sha256=sha256(path), run=str(runs / arm),
                         stop=stop, origin=origin, smoke_spec=str(spath),
                         smoke_run=str(root / 'smoke_runs' / f'{arm}_smoke'))
        print(f"[spec] {arm}: stop={stop} horizon={horizon} latent={latent_dir or 'base GT'}")

    enh = dict(manifest=str(root / 'manifest.csv'), out=str(root / 'runs' / 'pt_C'),
               steps=a.enh_steps, batch=32, lr=1e-4, warmup=200, min_lr_ratio=0.1,
               weight_decay=0.01, lpips_net='vgg', lpips_weight=0.1, edge_weight=0.15,
               blur_max=1.5, blur_prob=0.8, noise_max=0.02, noise_prob=0.8,
               seed=90, ckpt_every=2500, workers=8, pairs='all')
    (root / 'enhancer.json').write_text(json.dumps(enh, ensure_ascii=False, indent=2),
                                        encoding='utf-8')

    plan = dict(
        machine='96', repo=str(REPO), gpu=1, root=str(root),
        base=dict(run=str(base_run), ckpt=str(base_ckpt), sha256=manifest['sha256'], step=origin),
        train_csv=dict(path=train_csv, sha256=csv_sha,
                       identity_sha_stale_note=csv_note),
        eval=dict(csv='assets/new8_20261115/eval/eval_test200.csv',
                  sha256=sha256('assets/new8_20261115/eval/eval_test200.csv'),
                  writer_space='raw', n=200),
        klein_dir='assets/klein_quality256_capacity/train256',
        klein_latents_source='assets/klein_quality256_capacity/latents_s4',
        base_latents_dir=base_spec['config']['latent_shards_dir'],
        vae=base_spec['config']['vae_path'],
        vae_scaling_factor=base_spec['config']['vae_scaling_factor'],
        vae_shift_factor=base_spec['config']['vae_shift_factor'],
        threshold=a.threshold, shard_size=5120,
        arms=arms, enhancer=enh,
        eval_points=['base', 'pt_A0', 'pt_A', 'pt_B'],
        budget_hours=18, created=time.strftime('%F %T'))
    (root / 'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"[plan] wrote {root}/plan.json (fork origin step {origin}, ckpt {base_ckpt.name})")


if __name__ == '__main__':
    main()
