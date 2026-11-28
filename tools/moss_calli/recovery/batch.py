"""Small isolated capacity probes, including actual Adam states and EMA."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import torch
from .data import Data, PRUNE
from .engine import build, seed, update
from tools.moss_calli.prune_v2.selection import save_json


def worker(args):
    result = dict(microbatch=args.micro, checkpointing=args.checkpoint, compiled=args.compiled)
    try:
        data = Data(args.data)
        raw, ema, opt, scheduler, fresh = build(PRUNE / 'C/dense.pt', args.checkpoint)
        model = torch.compile(raw, dynamic=False) if args.compiled else raw
        batches = data.batches(0)
        seed()
        torch.cuda.reset_peak_memory_stats()
        records = [update(raw, model, ema, opt, scheduler, data, next(batches), s, args.micro) for s in range(3)]
        result.update(status='ok', mean_seconds=sum(r['seconds'] for r in records[1:]) / 2,
                      allocated=max(r['allocated'] for r in records), reserved=max(r['reserved'] for r in records),
                      model_parameters=sum(p.numel() for p in raw.parameters()), records=records)
    except torch.OutOfMemoryError:
        result.update(status='oom')
    save_json(args.out, result)
    print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--worker', action='store_true')
    p.add_argument('--micro', type=int, default=32)
    p.add_argument('--checkpoint', action='store_true')
    p.add_argument('--compiled', action='store_true')
    a = p.parse_args()
    if a.worker:
        worker(a); return
    a.out.mkdir(parents=True, exist_ok=True)
    results = []
    def probe(micro, checkpoint=False, compiled=False):
        path = a.out / f'm{micro}_cp{int(checkpoint)}_compiled{int(compiled)}.json'
        legacy = a.out / f'm{micro}_cp{int(checkpoint)}.json'
        if not compiled and legacy.exists() and not path.exists():
            path = legacy
        if not path.exists():
            command = [sys.executable, '-m', 'tools.moss_calli.recovery.batch', '--worker',
                       '--data', str(a.data), '--out', str(path), '--micro', str(micro)]
            if checkpoint: command.append('--checkpoint')
            if compiled: command.append('--compiled')
            subprocess.run(command, check=True)
        result = json.loads(path.read_text())
        results.append(result)
        print(f'[probe] micro={micro} checkpoint={checkpoint} status={result["status"]}', flush=True)
        return result
    for micro in (16, 32, 64, 128):
        result = probe(micro)
        if result['status'] == 'oom':
            probe(micro, True)
            break
    total = torch.cuda.get_device_properties(0).total_memory
    eager_legal = [r for r in results if r['status'] == 'ok' and r['allocated'] < total * .9]
    for r in sorted(eager_legal, key=lambda r: r['mean_seconds'])[:2]:
        probe(r['microbatch'], r['checkpointing'], True)
    probe(64, False, True)
    legal = [r for r in results if r['status'] == 'ok' and r.get('compiled') and r['allocated'] < total * .9]
    assert legal, 'No stable full-parameter batch configuration'
    best = min(legal, key=lambda r: r['mean_seconds'])
    save_json(a.out / 'SELECTED.json', dict(microbatch=best['microbatch'], checkpointing=best['checkpointing'],
        compiled_seconds=best['mean_seconds'], estimated_1k_minutes=best['mean_seconds'] * 1000 / 60,
        estimated_5k_hours=best['mean_seconds'] * 5000 / 3600,
        effective_batch=512, compile_measured=True, total_memory=total))


if __name__ == '__main__':
    torch.set_num_threads(8)
    main()
