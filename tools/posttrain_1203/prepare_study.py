"""Seal a matched 3k control / foreground-weighted FM continuation."""
import copy
import json
from pathlib import Path
import torch

ROOT = Path('/root/Workspace/DiT')
BASE = ROOT/'assets/flux-full'
PARENT_RUN = BASE/'runs/S4_top8_flux_full_100k'
PARENT = PARENT_RUN/'checkpoints/0100000.pt'
ALPHA = 2.0
STOP = 103000
LR_PEAK = .5
EMA_DECAY = .999
EVAL_CSV = '/root/Workspace/DiT/assets/remote96_eval_20261121/eval/eval_test200.csv'


def main():
    completion = json.loads((PARENT_RUN/'completion.json').read_text())
    parent = json.loads((PARENT_RUN/'identity.json').read_text())
    marker = json.loads(PARENT.with_suffix('.pt.done').read_text())
    if (completion['step'] != 100000 or completion['stopped'] is not False or
            completion['checkpoint_sha256'] != marker['sha256'] or
            marker['atomic'] is not True or marker['step'] != 100000):
        raise ValueError('Parent completion and checkpoint publication disagree')
    checkpoint = torch.load(PARENT, map_location='cpu', weights_only=False)
    if (checkpoint['train_steps'] != 100000 or checkpoint['matrix_identity'] != parent or
            len(checkpoint['opt']['param_groups']) != 3 or not checkpoint['rng']):
        raise ValueError('Parent model, optimizer topology or RNG state is not the expected full-resume endpoint')
    source = json.loads((BASE/'continue_100k.json').read_text())
    if source['config'] != json.loads((PARENT_RUN/'resolved_config.json').read_text()):
        raise ValueError('Parent resolved config differs from the sealed 100k recipe')
    root = BASE/'posttrain_1203'
    root.mkdir(parents=True,exist_ok=True)
    cache = root/'foreground_occupancy_32.npz'
    base_spec = copy.deepcopy(source)
    arms = {}
    for arm, strength in (('control', 0.), ('foreground_alpha2', ALPHA)):
        run = BASE/'runs'/f'S4_top8_flux_full_posttrain_1203_{arm}'
        spec = copy.deepcopy(base_spec)
        spec.update(arm=arm, initialization='resume', source=str(PARENT),
                    continues_identity=parent,
                    schedule_restart=dict(origin=100000, horizon=3000,
                                          warmup=200, peak_scale=LR_PEAK),
                    sampler_epoch_steps=1000, sampler_epoch_origin=0,
                    restart_base_lrs=checkpoint['scheduler']['base_lrs'],
                    sampler_seed=int(source['config']['seed']),
                    ema_decay=EMA_DECAY,
                    ema_interval=source['config']['ema_interval'],
                    ema_warmup=source['config']['ema_warmup'])
        spec['config'].update(output=str(run), max_steps=STOP, lr_decay_steps=STOP,
                              pair_fraction=0., eval_csv=EVAL_CSV,ckpt_every=1000,eval_every=1000)
        spec['milestones']=[101000,102000,STOP]
        treatment = strength > 0
        spec['identity'] = dict(
            study='top8_flux_full_foreground_fm_20261203', arm=arm,
            parent_identity=parent, initialization='resume', resume_checkpoint=str(PARENT),
            resume_checkpoint_sha256=marker['sha256'],
            sampler='unchanged WeightedEpochSampler over train_weighted_50k.csv',
            objective=('FM MSE' if not treatment else
                       'target-ink occupancy weighted FM MSE, per-image mean weight 1'),
            foreground=dict(cache=str(cache) if treatment else '', strength=strength,
                            formula='normalize_mean(1 + strength * mean(255-gray)/255 on 8x8 cells)'),
            schedule_restart=spec['schedule_restart'],
            contract=dict(start=100000, stop=STOP, global_batch=spec['config']['batch'],
                          seed=spec['config']['seed'], optimizer='full resume',
                          sampler_epoch_steps=1000,
                          sampler_epoch_origin=0, restart_base_lrs=spec['restart_base_lrs'],
                          rng='full resume; same source state for both arms',
                          parent_lr=[float(x) for x in checkpoint['scheduler']['_last_lr']],
                          ema_interval=source['config']['ema_interval'],
                          ema_warmup=source['config']['ema_warmup']))
        spec_path = root/f'{arm}.json'
        data = json.dumps(spec, ensure_ascii=False, indent=2)
        if spec_path.exists() and spec_path.read_text(encoding='utf-8') != data:
            raise FileExistsError(f'Refusing to change sealed spec: {spec_path}')
        if (run/'identity.json').exists():
            existing_identity=json.loads((run/'identity.json').read_text())
            if existing_identity!=spec['identity']:
                raise FileExistsError(f'Existing run belongs to another identity: {run}')
        if not spec_path.exists():
            spec_path.write_text(data, encoding='utf-8')
        run.mkdir(parents=True, exist_ok=True)
        config_path = root/f'{arm}_config.json'
        train_config = dict(spec=str(spec_path), resume=str(PARENT), run=str(run), stop=STOP,
                            foreground_cache=str(cache), foreground_strength=strength, arm=arm)
        config_path.write_text(json.dumps(train_config, ensure_ascii=False, indent=2), encoding='utf-8')
        arms[arm] = dict(spec=str(spec_path), config=str(config_path), run=str(run), strength=strength)
    manifest = dict(state='prepared', parent=str(PARENT), parent_sha256=marker['sha256'],
                    start=100000, stop=STOP, arms=arms,
                    objective='one target-derived foreground FM reweight; no extra channel or sampler change',
                    gate='post-training eval200 structure/ink plus ink/blank/geometry checks')
    (root/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
