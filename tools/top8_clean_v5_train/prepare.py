"""Prepare an audited clean-data phase with difficulty-weighted writer/script slots."""
import copy
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path('/root/Workspace/DiT')
OLD = ROOT / 'assets/top8_merged_v4_20261127'
CLEAN = ROOT / 'assets/top8_clean_v5_final2_20261128'
OUT = ROOT / 'assets/top8_clean_v5_train_20261128'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    OUT.mkdir(exist_ok=True)
    source = CLEAN / 'train.csv'
    verification = json.loads((CLEAN / 'verification.json').read_text())
    assert sha(source) == verification['manifest_sha256']['train.csv']
    with source.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    assert len(rows) == verification['train_rows'] == 124486
    assert len({r['img_id'] for r in rows}) == len(rows)
    assert len({r['pixel_sha256'] for r in rows}) == len(rows)
    assert all(r['disposition'] == 'train' and not r['review_flags'] and
               not r['reject_reasons'] and float(r['sample_weight']) > 0 for r in rows)
    slots = defaultdict(list)
    for r in rows:
        slots[r['calligrapher'] + '/' + r['script']].append(r)
    # Fixed eval200 is allocation/tuning evidence from this phase onward, not an
    # independent final test. Never use excluded writer/script cells as proxies.
    metrics = defaultdict(list)
    for step in ('0035000', '0037500'):
        with (OLD / 'cpu_eval' / step / 'eval_stdskel_batch.csv').open() as f:
            for r in csv.DictReader(f):
                key = r['calligrapher'] + '/' + r['script']
                if key in slots:
                    metrics[key].append(r)
    scores = {k: statistics.mean(.5 * float(r['lpips']) +
                                .5 * (1 - float(r['ink_ssim'])) for r in rs)
              for k, rs in metrics.items()}
    baseline = statistics.mean(scores.values())
    multipliers = {k: max(.65, min(1.6, (scores.get(k, baseline) / baseline) ** 2))
                   for k in slots}
    total = sum(multipliers.values())
    report = []
    for key, rs in sorted(slots.items()):
        mass = multipliers[key] / total
        groups = {g: [r for r in rs if r['dataset_group'] == g] for g in ('new', 'flux')}
        assert sum(map(len, groups.values())) == len(rs)
        group_mix = {'new': .7, 'flux': .3} if all(groups.values()) else {
            g: float(bool(v)) for g, v in groups.items()}
        for group, members in groups.items():
            for r in members:
                r['sample_weight'] = f'{mass * group_mix[group] / len(members):.16e}'
        report.append(dict(slot=key, rows=len(rs), new=len(groups['new']),
                           flux=len(groups['flux']), eval_observations=len(metrics[key]),
                           difficulty=scores.get(key), multiplier=multipliers[key],
                           target_fraction=mass, source_fraction=group_mix))
    target = OUT / 'train.csv'
    if target.exists():
        raise FileExistsError(target)
    with target.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    completion = json.loads((OLD / 'runs/S4_top8_merged_v4/completion.json').read_text())
    checkpoint = Path(completion['checkpoint'])
    assert completion['stopped'] and checkpoint.with_suffix('.pt.done').is_file()
    assert sha(checkpoint) == completion['checkpoint_sha256']
    old_spec = json.loads((OLD / 's4_top8_merged.json').read_text())
    spec = copy.deepcopy(old_spec)
    start, additional = completion['step'], 20000
    run = OUT / 'runs/S4_top8_clean_v5'
    spec.update(arm='top8_clean_v5_difficulty_20261128', initialization='resume',
                source=str(checkpoint), continues_identity=old_spec['identity'],
                calibrate_gains=False,
                schedule_restart=dict(origin=start, horizon=additional, warmup=500, peak_scale=1.0))
    cfg = spec['config']
    cfg.update(data_csv=str(target), latent_shards_dir=str(OUT / 'latents'),
               output=str(run), pair_fraction=0., max_steps=start + additional,
               lr_decay_steps=start + additional, lr=3e-5, lr_backbone=3e-5,
               lr_style_repr=3e-5, lr_style_inj=3e-5, warmup=500)
    spec['milestones'] = sorted({start + x for x in (100, 500, 1000, 2500, 5000, 10000, 15000, additional)})
    spec['identity'] = dict(study='top8_clean_v5_train_20261128', arm=spec['arm'],
                            config=copy.deepcopy(cfg), train_csv_sha256=sha(target),
                            sampling='csv_weighted_all_rows_v1',
                            source_checkpoint_sha256=completion['checkpoint_sha256'],
                            schedule_restart=spec['schedule_restart'],
                            contract=dict(global_batch=cfg['batch'], seed=cfg['seed'],
                                          previous_steps=start, additional_steps=additional))
    save(OUT / 'spec.json', spec)
    save(OUT / 'allocation.json', dict(
        rows=len(rows), input_csv=str(source), input_sha256=sha(source),
        train_csv_sha256=sha(target), eval_steps=[35000, 37500],
        difficulty_rule='mean(0.5*LPIPS + 0.5*(1-ink_SSIM)); slot multiplier=clip((difficulty/slot_mean)^2,0.65,1.6); no-eval slot=1',
        source_rule='within each slot: 70% new / 30% cleaned flux when both available',
        evaluation_use='eval200 is now allocation tuning evidence; not an independent final test',
        source_checkpoint=completion, slots=report))
    for r in report:
        print(json.dumps(r, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
