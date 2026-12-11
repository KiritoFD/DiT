"""Exploratory alpha=.5 continuation; reuse the completed matched control."""
import copy
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess

ROOT = Path('/root/Workspace/DiT')
BASE = ROOT/'assets/flux-full'
STUDY = BASE/'posttrain_1203'
ARM = 'foreground_alpha05'
RUN = BASE/'runs'/f'S4_top8_flux_full_posttrain_1203_{ARM}'
PY = '/root/miniconda3/envs/flux_klein_clean/bin/python'
EVAL_PY = '/root/miniconda3/envs/s4_cpu_eval/bin/python'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def seal(path, value):
    if path.exists():
        if read(path) != value:
            raise FileExistsError(f'Sealed configuration differs: {path}')
        return
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()


def published(path):
    marker = read(path.with_suffix('.pt.done'))
    if (marker['atomic'] is not True or marker['step'] != int(path.stem) or
            marker['size'] != path.stat().st_size):
        raise ValueError(f'Invalid published checkpoint: {path}')
    return marker


def prepare():
    source = read(STUDY/'foreground_alpha2.json')
    config = read(STUDY/'foreground_alpha2_config.json')
    parent = Path(source['source'])
    marker = published(parent)
    completion = read(parent.parent.parent/'completion.json')
    if (source['arm'] != 'foreground_alpha2' or
            source['identity']['foreground']['strength'] != 2.0 or
            config['resume'] != str(parent) or marker['step'] != 100000 or
            completion['stopped'] is not False or completion['step'] != 100000 or
            completion['checkpoint_sha256'] != marker['sha256'] or
            source['identity']['resume_checkpoint_sha256'] != marker['sha256']):
        raise ValueError('Source is not the sealed full-state 100k alpha2 fork')
    spec = copy.deepcopy(source)
    spec['arm'] = spec['identity']['arm'] = ARM
    spec['config']['output'] = str(RUN)
    spec['identity']['foreground']['strength'] = .5
    spec_path = STUDY/f'{ARM}.json'
    config.update(arm=ARM, spec=str(spec_path), run=str(RUN), foreground_strength=.5)
    if config['stop'] != 103000 or config['foreground_cache'] != spec['identity']['foreground']['cache']:
        raise ValueError('Unexpected endpoint or foreground cache')
    if not Path(config['foreground_cache']).is_file():
        raise FileNotFoundError(config['foreground_cache'])
    seal(spec_path, spec)
    seal(STUDY/f'{ARM}_config.json', config)
    RUN.mkdir(parents=True, exist_ok=True)
    return spec, parent


def resolve_resume(spec, parent):
    if (RUN/'identity.json').exists() and read(RUN/'identity.json') != spec['identity']:
        raise ValueError(f'Foreign run identity: {RUN}')
    endpoint = RUN/'checkpoints/0103000.pt'
    if (RUN/'completion.json').exists():
        complete = read(RUN/'completion.json')
        if complete['step'] == 103000 and complete['stopped'] is False:
            marker = published(endpoint)
            if (complete['checkpoint_sha256'] != marker['sha256'] or
                    Path(complete['checkpoint']).resolve() != endpoint.resolve()):
                raise ValueError('Completion and endpoint publication disagree')
            return None
    checkpoints = sorted(p.with_suffix('') for p in (RUN/'checkpoints').glob('*.pt.done'))
    resume = checkpoints[-1] if checkpoints else parent
    if not 100000 <= published(resume)['step'] < 103000:
        raise ValueError('Endpoint lacks normal completion; inspect before resuming')
    return resume


def gpu_idle():
    name = subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=name',
                                    '--format=csv,noheader'], text=True)
    pids = subprocess.check_output(['nvidia-smi', '--id=0', '--query-compute-apps=pid',
                                    '--format=csv,noheader'], text=True)
    if 'RTX 3090' not in name or pids.strip():
        raise RuntimeError(f'Require idle RTX 3090: {name.strip()}, processes={pids.strip()}')


def main():
    import fcntl
    os.chdir(ROOT)
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    child = None
    interrupted = False
    def status(state, code=None):
        value = dict(state=state, arm=ARM, pid=child.pid if child else None,
                     queue_pid=os.getpid(), updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                     exit_code=code)
        path = STUDY/'status_alpha05.json'
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
        temporary.replace(path)
    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True
        if child:
            child.send_signal(signal.SIGTERM)
        else:
            status('interrupted', 75)
            raise SystemExit(75)
    def execute(phase, command, log, cpu=False):
        nonlocal child
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if cpu else '0')
        with log.open('a', encoding='utf-8') as stream:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, env=env)
            status(phase)
            code = child.wait()
        child = None
        if interrupted or code == 75:
            status('interrupted', 75)
            raise SystemExit(75)
        if code:
            status('failed', code)
            raise subprocess.CalledProcessError(code, command)
        status(phase+'_complete')
    with (BASE/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        status('preparing')
        spec, parent = prepare()
        resume = resolve_resume(spec, parent)
        if resume:
            gpu_idle()
            execute('training', [PY, '-u', '-m', 'tools.posttrain_1203.train.train', '--config',
                    str(STUDY/f'{ARM}_config.json'), '--resume', str(resume)], RUN/'train.log')
            if resolve_resume(spec, parent) is not None:
                raise ValueError('Training exited without a normally published 103k endpoint')
        gpu_idle()
        out = RUN/'gpu_eval_103k'
        execute('evaluating', [EVAL_PY, '-u', '-m', 'tools.posttrain_1203.evaluate', '--checkpoint',
                str(RUN/'checkpoints/0103000.pt'), '--csv', spec['config']['eval_csv'], '--out', str(out)], STUDY/'eval_alpha05.log')
        control = BASE/'runs/S4_top8_flux_full_posttrain_1203_control/gpu_eval_103k'
        execute('comparing', [EVAL_PY, '-m', 'tools.posttrain_1203.compare', '--parent',
                str(STUDY/'eval_100k/eval_stdskel_batch.csv'), '--control', str(control/'eval_stdskel_batch.csv'),
                '--treatment', str(out/'eval_stdskel_batch.csv'), '--out', str(STUDY/'results_alpha05.json')],
                STUDY/'compare_alpha05.log', cpu=True)
        status('complete')


if __name__ == '__main__':
    main()
