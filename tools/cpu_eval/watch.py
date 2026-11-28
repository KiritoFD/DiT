"""CPU-only asynchronous S4 validation of published checkpoints."""
import os
import multiprocessing

worker_identity = multiprocessing.current_process()._identity
if worker_identity:
    worker_cores = list(range(10)) + list(range(14, 20))
    os.sched_setaffinity(0, {worker_cores[(worker_identity[0]-1) % len(worker_cores)]})
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import time
import torch
from src.unet.io import load, evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(20)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    while True:
        checkpoints = sorted((args.run / 'checkpoints').glob('*.pt'), reverse=True)[:1]
        for checkpoint in checkpoints:
            if not checkpoint.with_suffix('.pt.done').exists():
                continue
            output = args.out / checkpoint.stem
            if (output / 'complete.json').exists():
                continue
            output.mkdir(exist_ok=True)
            started = time.time()
            status = dict(checkpoint=str(checkpoint), phase='loading', started=started, device='cpu')
            (args.out / 'status.json').write_text(json.dumps(status))
            model, config, state = load(str(checkpoint), 'cpu', use_ema=True)
            with open(config.data_csv, encoding='utf-8-sig') as handle:
                character_ids = {row['character']: int(row['character_id']) for row in csv.DictReader(handle)}
            with args.csv.open(encoding='utf-8-sig') as handle:
                reader = csv.DictReader(handle)
                fields = reader.fieldnames
                rows = list(reader)
            for row in rows:
                if row['character'] not in character_ids:
                    character_ids[row['character']] = max(character_ids.values()) + 1
                row['character_id'] = character_ids[row['character']]
            aligned_csv = output / 'validation.csv'
            with aligned_csv.open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            evaluation_remap = output / 'char_remap.json'
            evaluation_remap.write_text(json.dumps({str(value): value for value in character_ids.values()}))
            config = replace(config, eval_csv=str(aligned_csv), char_remap_json=str(evaluation_remap), eval_batch=1, output=str(output))
            status.update(phase='evaluating', step=int(state['train_steps']))
            (args.out / 'status.json').write_text(json.dumps(status))
            from tools.cpu_eval.parallel import install
            install(checkpoint, output)
            with torch.inference_mode():
                result = evaluate(model, config, state['train_steps'], str(output), use_ema=True)
            status.update(phase='complete', seconds=time.time()-started, result=result)
            (output / 'complete.json').write_text(json.dumps(status, default=str))
            (args.out / 'status.json').write_text(json.dumps(status, default=str))
            del model, state
        time.sleep(45)


if __name__ == '__main__':
    main()
