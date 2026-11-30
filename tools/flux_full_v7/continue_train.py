"""Continue the completed 50k flux-full run with a separate 50k LR phase."""
import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/root/Workspace/DiT')
BASE = ROOT / 'assets/flux-full'
SOURCE_RUN = BASE / 'runs/S4_top8_flux_full'
RUN = BASE / 'runs/S4_top8_flux_full_100k'
PYTHON = '/root/miniconda3/envs/flux_klein_clean/bin/python'
TARGET_SHARES = {
    '怀素/草': 0.11,
    '欧阳询/楷': 0.16,
    '王羲之/楷': 0.20,
    '王羲之/行': 0.10,
    '米芾/行': 0.07,
    '苏轼/行': 0.07,
    '宋徽宗/楷': 0.11,
    '颜真卿/楷': 0.12,
    '黄庭坚/行': 0.06,
}


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def build_weighted_csv(source, destination):
    with source.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    counts = {}
    for row in rows:
        slot = f"{row['calligrapher']}/{row['script']}"
        counts[slot] = counts.get(slot, 0) + 1
    if set(counts) != set(TARGET_SHARES):
        raise ValueError(f'Unexpected training slots: {counts}')
    if abs(sum(TARGET_SHARES.values()) - 1.) > 1e-9:
        raise ValueError('Target slot shares must sum to 1')
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    for row in rows:
        slot = f"{row['calligrapher']}/{row['script']}"
        row['sample_weight'] = f'{TARGET_SHARES[slot] / counts[slot]:.16e}'
    with destination.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return dict(rows=len(rows), counts=counts, target_shares=TARGET_SHARES,
                prior_shares={slot: count / len(rows) for slot, count in counts.items()},
                train_csv=str(destination),
                expected_rows_per_batch={slot: 512 * share for slot, share in TARGET_SHARES.items()})


def prepare_weighted_csv(source, destination, report_path):
    if destination.exists():
        if not report_path.is_file():
            raise FileExistsError('Weighted train.csv exists without its sampling report')
        report = json.loads(report_path.read_text(encoding='utf-8'))
        with source.open(encoding='utf-8-sig', newline='') as handle:
            counts = {}
            for row in csv.DictReader(handle):
                slot = f"{row['calligrapher']}/{row['script']}"
                counts[slot] = counts.get(slot, 0) + 1
        if report.get('target_shares') != TARGET_SHARES or report.get('counts') != counts:
            raise ValueError('Existing weighted CSV report does not match this continuation')
        return report
    report = build_weighted_csv(source, destination)
    save(report_path, report)
    return report


def main():
    import fcntl
    os.chdir(ROOT)
    with (BASE / 'continuation.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = json.loads((BASE / 'spec.json').read_text())
        original_identity = copy.deepcopy(spec['identity'])
        checkpoint = SOURCE_RUN / 'checkpoints/0050000.pt'
        source_done = checkpoint.with_suffix('.pt.done')
        if not checkpoint.is_file() or not source_done.is_file():
            raise FileNotFoundError(f'50k endpoint is not fully published: {checkpoint}')
        source_done_record = json.loads(source_done.read_text())
        if source_done_record.get('step') != 50000 or source_done_record.get('atomic') is not True:
            raise ValueError(f'Unexpected endpoint marker: {source_done_record}')
        completion = json.loads((SOURCE_RUN / 'completion.json').read_text())
        if (completion.get('step') != 50000 or completion.get('stopped') or
                completion.get('checkpoint') != str(checkpoint) or
                completion.get('checkpoint_sha256') != source_done_record.get('sha256')):
            raise ValueError('50k completion and published checkpoint marker disagree')
        weighted_csv = BASE / 'train_weighted_50k.csv'
        weighting = prepare_weighted_csv(BASE / 'train.csv', weighted_csv,
                                         BASE / 'continuation_sampling.json')
        spec['arm'] = 'top8_flux_full_continue_50k_to_100k'
        spec['continues_identity'] = original_identity
        spec['schedule_restart'] = dict(origin=50000, horizon=50000, warmup=500, peak_scale=0.5)
        spec['config'].update(data_csv=str(weighted_csv), output=str(RUN), max_steps=100000,
                              lr_decay_steps=100000)
        spec['milestones'] = list(range(55000, 100001, 5000))
        spec['identity'] = dict(study='top8_flux_full_continue_50k_to_100k',
                                arm=spec['arm'], config=copy.deepcopy(spec['config']),
                                parent_identity=original_identity, resume_checkpoint=str(checkpoint),
                                resume_checkpoint_sha256=source_done_record['sha256'],
                                schedule_restart=spec['schedule_restart'],
                                sampling='slot_weighted_v1', target_slot_shares=TARGET_SHARES,
                                contract=dict(global_batch=spec['config']['batch'],
                                seed=90, start_step=50000, max_steps=100000))
        spec_path = BASE / 'continue_100k.json'
        if spec_path.exists():
            prior = json.loads(spec_path.read_text(encoding='utf-8'))
            if prior.get('identity') != spec['identity']:
                raise FileExistsError(f'Continuation spec belongs to another run: {spec_path}')
        save(spec_path, spec)
        with (BASE / 'pipeline.lock').open('a') as gpu_lock:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX)
            if (RUN / 'completion.json').is_file() or list((RUN / 'checkpoints').glob('*.pt')):
                raise RuntimeError('Continuation already has checkpoints; do not duplicate it')
            save(BASE / 'continuation_status.json', dict(state='launching', source=str(checkpoint),
                                                       start=50000, stop=100000, updated=time.time()))
            command = [PYTHON, '-u', '-m', 'tools.flux_full_v7.train', '--spec', str(spec_path),
                       '--resume', str(checkpoint), '--stop', '100000', '--run', str(RUN)]
            print('Launching:', command, flush=True)
            with (BASE / 'train_continue.log').open('a') as log:
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=subprocess.STDOUT)
                save(BASE / 'continuation_status.json', dict(state='running', pid=process.pid,
                        source=str(checkpoint), start=50000, stop=100000, updated=time.time()))
                result = process.wait()
            save(BASE / 'continuation_status.json', dict(state='exited', returncode=result,
                                                       updated=time.time()))
            if result:
                raise SystemExit(result)


if __name__ == '__main__':
    main()
