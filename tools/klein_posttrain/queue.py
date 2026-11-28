# -*- coding: utf-8 -*-
"""Klein 后训练串行队列（2026-11-16 计划, GPU1 专用, fail-fast, 可恢复）。

阶段: P0 数据/latent 预检 -> P1 pt_A -> P2 pt_A0 -> P3 pt_B -> P4 enhancer -> P5 统一评测。
铁律:
  * 只用 GPU1（plan['gpu']），GPU0 属 zlt 服务，预检只看 GPU1 与根盘；
  * 任一子命令 rc!=0 -> status.json(failed) + 立即退出，绝不静默跳过；
  * 每阶段完成落 markers/<P>.json（记录边界 ckpt 的 sha），重跑自动跳过已完成阶段；
  * 训练阶段中断可续：fork symlink + latest ckpt resume（serial.py 同款机制）；
  * 每 run 只留最近 2 个 ckpt，旧 ckpt 挪 /dev/shm/DiT_96_ckpts/（Disk.md 政策）。

用法（tmux 内）:
  cd /root/Workspace/xy/DiT
  python -m tools.klein_posttrain.queue --plan assets/klein_posttrain_20261116/plan.json --execute
"""
import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GPU_MIN_FREE_MIB = 40000
GPU_EVAL_FREE_MIB = 30000
DISK_MIN_GB = 20


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def status(root, state, **kw):
    payload = dict(state=state, ts=time.strftime('%F %T'), **kw)
    (root / 'status.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                      encoding='utf-8')
    print('[queue] ' + json.dumps(payload, ensure_ascii=False), flush=True)


def gpu1_free():
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.total,memory.used',
         '--format=csv,noheader,nounits', '-i', str(1)], text=True).strip()
    total, used = (int(v) for v in out.split(','))
    return total - used


def preflight(gpu_needed_mib):
    free_gb = shutil.disk_usage(REPO).free / 2**30
    if free_gb < DISK_MIN_GB:
        raise RuntimeError(f'root disk {free_gb:.1f}G < {DISK_MIN_GB}G -- janitor first, then retry')
    if gpu_needed_mib:
        for attempt in range(6):
            free = gpu1_free()
            if free >= gpu_needed_mib:
                print(f'[queue] preflight OK: GPU1 free {free} MiB', flush=True)
                return
            wait = 120
            print(f'[queue] GPU1 free {free} < {gpu_needed_mib} MiB; '
                  f'retry {attempt+1}/6 in {wait}s', flush=True)
            time.sleep(wait)
        raise RuntimeError('GPU1 never freed up -- refusing to contend for VRAM')


def call(cmd, log, env):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as stream:
        child = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, cwd=REPO, env=env)
        while child.poll() is None:
            time.sleep(2)
    return child.returncode


def flag(flag_name, values):
    """argparse action='append' 需要逐个重复 --flag。"""
    return [x for v in values for x in (flag_name, v)]


def verify_ckpt(path, expect_step):
    manifest = json.loads(Path(str(path) + '.done').read_text())
    if Path(path).stat().st_size != manifest['size'] or sha256(path) != manifest['sha256']:
        raise ValueError('corrupt checkpoint: ' + str(path))
    if expect_step is not None and manifest['step'] != expect_step:
        raise ValueError(f"checkpoint step {manifest['step']} != expected {expect_step}")
    return manifest


def latest_done(run_dir):
    dones = sorted((Path(run_dir) / 'checkpoints').glob('*.pt.done'))
    return Path(str(dones[-1])[:-5]) if dones else None


def fork_symlink(run_dir, source):
    """把分叉源 ckpt 链入新 run（serial.py 同款），返回 (resume_path, step)。"""
    target = Path(run_dir) / 'checkpoints' / Path(source).name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.symlink_to(Path(source).resolve())
    done = Path(str(target) + '.done')
    if not done.exists():
        done.symlink_to(Path(str(source) + '.done').resolve())
    step = verify_ckpt(target, None)['step']
    return target, step


def janitor(run_dir, shm_root):
    """每 run 磁盘上只留最近 2 个 ckpt；更旧的挪 /dev/shm（不删）。"""
    ck_dir = Path(run_dir) / 'checkpoints'
    pts = sorted(ck_dir.glob('*.pt'))
    keep = {p.name for p in pts[-2:]}
    dst = Path(shm_root) / str(run_dir).replace('/', '_')
    dst.mkdir(parents=True, exist_ok=True)
    moved = []
    for pt in pts:
        if pt.name in keep or pt.is_symlink():
            continue
        for src in (pt, Path(str(pt) + '.done')):
            if src.exists():
                (dst / src.name).unlink(missing_ok=True)
                shutil.move(str(src), str(dst / src.name))  # overlay -> tmpfs
        moved.append(pt.name)
    if moved:
        print(f"[janitor] {run_dir}: moved {moved} -> {dst} (kept {sorted(keep)})", flush=True)


def marker_ok(root, stage):
    m = root / 'markers' / f'{stage}.json'
    if not m.exists():
        return False
    data = json.loads(m.read_text())
    try:
        if 'report' in data and not Path(data['report']).exists():
            raise ValueError('p0 report missing')
        if 'checkpoint' in data:
            verify_ckpt(data['checkpoint'], data.get('step'))
        if 'eval' in data:
            for ep, info in data['eval'].items():
                result = json.loads((Path(info['out']) / 'result.json').read_text())
                if abs(result.get('n', -1) - info['n']) > 0:
                    raise ValueError(f'eval {ep}: n mismatch')
        if 'boards' in data and not (Path(data['boards']) / 'reference_grid.png').exists():
            raise ValueError('boards incomplete')
        return True
    except (OSError, ValueError, KeyError) as exc:
        print(f'[queue] marker {stage} stale ({exc}); re-running stage', flush=True)
        return False


def mark(root, stage, **kw):
    d = root / 'markers'; d.mkdir(parents=True, exist_ok=True)
    (d / f'{stage}.json').write_text(json.dumps(kw, ensure_ascii=False, indent=2), encoding='utf-8')


def train_stage(root, plan, env, arm):
    info = plan['arms'][arm]
    run_dir = info['run']
    stop = info['stop']
    resume, _ = fork_symlink(run_dir, plan['base']['ckpt'])
    cmd = [sys.executable, '-u', '-m', 'tools.style_matrix.runtime.train',
           '--spec', info['spec'], '--stop', str(stop), '--run', run_dir, '--resume', str(resume)]
    rc = call(cmd, Path(run_dir) / 'console.log', env)
    if rc:
        raise SystemExit(rc)
    boundary = Path(run_dir) / 'checkpoints' / f'{stop:07d}.pt'
    verify_ckpt(boundary, stop)
    return boundary


def eval_stage(root, plan, env):
    import glob
    enh_ckpt = json.loads((Path(plan['enhancer']['out']) / 'completion.json').read_text())['checkpoint']
    eval_root = Path(plan['root']) / 'eval'; eval_root.mkdir(parents=True, exist_ok=True)
    eval_info, sample_dirs = {}, {}
    for ep in plan['eval_points']:
        ck = plan['base']['ckpt'] if ep == 'base' else \
            Path(plan['arms'][ep]['run']) / 'checkpoints' / f"{plan['arms'][ep]['stop']:07d}.pt"
        verify_ckpt(ck, plan['arms'][ep]['stop'] if ep != 'base' else plan['base']['step'])
        out = eval_root / ep
        cmd = [sys.executable, '-u', '-m', 'tools.style_matrix.runtime.evaluate',
               '--checkpoint', str(ck), '--csv', plan['eval']['csv'], '--out', str(out),
               '--writer-space', plan['eval']['writer_space']]
        rc = call(cmd, out / 'console.log', env)
        if rc:
            raise SystemExit(rc)
        result = json.loads((out / 'result.json').read_text())
        if abs(result.get('n', -1) - plan['eval']['n']) > 0:
            raise ValueError(f'eval {ep}: n={result.get("n")} != {plan["eval"]["n"]}')
        hits = sorted(glob.glob(str(out / 'eval_samples_ctrl' / 'step*' / '*' / 'g0.png')))
        if not hits:
            raise ValueError(f'eval {ep}: no sample PNGs written')
        sample_dirs[ep] = str(Path(hits[0]).parent)
        eval_info[ep] = dict(out=str(out), n=plan['eval']['n'], checkpoint_sha256=sha256(ck),
                             sample_dir=sample_dirs[ep], metrics={k: result[k] for k in
                             ('ssim', 'lpips', 'ink_iou') if k in result})
        print(f'[eval] {ep}: {eval_info[ep]["metrics"]}', flush=True)
    # enhancer cross-test on every arm's samples
    for ep in plan['eval_points']:
        cmd = [sys.executable, '-u', '-m', 'tools.klein_posttrain.apply_enhancer',
               '--ckpt', enh_ckpt, '--in', sample_dirs[ep],
               '--out', str(eval_root / f'{ep}_enh_samples')]
        rc = call(cmd, eval_root / f'{ep}_enh_console.log', env)
        if rc:
            raise SystemExit(rc)
    pairs = [f'{ep}_enh={eval_root}/{ep}_enh_samples:{sample_dirs[ep]}' for ep in plan['eval_points']]
    rc = call([sys.executable, '-u', '-m', 'tools.klein_posttrain.eval_metrics',
               *flag('--pair', pairs), '--out', str(eval_root / 'enh_metrics')],
              eval_root / 'metrics_console.log', env)
    if rc:
        raise SystemExit(rc)
    arm_args = []
    for ep in plan['eval_points']:
        arm_args += [f'{ep}={sample_dirs[ep]}', f'{ep}_enh={eval_root}/{ep}_enh_samples']
    rc = call([sys.executable, '-u', '-m', 'tools.klein_posttrain.boards',
               *flag('--arm', arm_args), '--out', str(eval_root / 'boards')],
              eval_root / 'boards_console.log', env)
    if rc:
        raise SystemExit(rc)
    return dict(eval=eval_info, boards=str(eval_root / 'boards'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--only', default='', help='run a single stage (P0..P5), dev/debug')
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text(encoding='utf-8'))
    root = Path(plan['root'])
    if not a.execute:
        print(json.dumps(plan['arms'], indent=2)[:2000])
        return
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(plan['gpu'])}
    stopped = [False]

    def request_stop(*_):
        stopped[0] = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    stages = ['P0', 'P1', 'P2', 'P3', 'P4', 'P5']
    if a.only:
        stages = [a.only]
    for stage in stages:
        if stopped[0]:
            raise SystemExit(75)
        if marker_ok(root, stage):
            print(f'[queue] {stage} already complete, skip', flush=True)
            continue
        status(root, 'running', stage=stage)
        begun = time.monotonic()
        if stage == 'P0':
            preflight(GPU_EVAL_FREE_MIB)
            rc = call([sys.executable, '-u', '-m', 'tools.klein_posttrain.p0_prepare',
                       '--plan', str(root / 'plan.json')],
                      root / 'logs' / 'P0.log', env)
            if rc:
                raise SystemExit(rc)
            mark(root, stage, report=str(root / 'p0_report.json'))
        elif stage in ('P1', 'P2', 'P3'):
            arm = {'P1': 'pt_A', 'P2': 'pt_A0', 'P3': 'pt_B'}[stage]
            preflight(GPU_MIN_FREE_MIB)
            boundary = train_stage(root, plan, env, arm)
            janitor(plan['arms'][arm]['run'], '/dev/shm/DiT_96_ckpts')
            mark(root, stage, checkpoint=str(boundary), step=plan['arms'][arm]['stop'])
        elif stage == 'P4':
            preflight(GPU_MIN_FREE_MIB)
            rc = call([sys.executable, '-u', '-m', 'tools.klein_posttrain.train_enhancer',
                       '--config', str(root / 'enhancer.json')],
                      root / 'logs' / 'P4.log', env)
            if rc:
                raise SystemExit(rc)
            completion = json.loads((Path(plan['enhancer']['out']) / 'completion.json').read_text())
            if sha256(completion['checkpoint']) != completion['checkpoint_sha256']:
                raise ValueError('enhancer final checkpoint failed sha check')
            mark(root, stage, checkpoint=completion['checkpoint'], step=completion['step'])
        elif stage == 'P5':
            preflight(GPU_EVAL_FREE_MIB)
            info = eval_stage(root, plan, env)
            mark(root, stage, boards=info['boards'], eval=info['eval'])
        status(root, 'stage_complete', stage=stage,
               seconds=round(time.monotonic() - begun, 1))
    status(root, 'queue_complete')


if __name__ == '__main__':
    main()
