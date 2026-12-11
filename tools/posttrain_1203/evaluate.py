"""Native GPU eval200; run with the CUDA-capable s4_cpu_eval environment."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

METRICS = ('ssim', 'lpips', 'ink_ssim', 'ink_iou', 'skel_iou',
           'frag_ratio', 'hole_pred', 'hole_gt', 'soft_ink_ratio', 'gt_soft_mass')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def validate_metrics(output, expected, step, set_name):
    path = output/'eval_stdskel_batch.csv'
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(expected) or len({int(row['img_id']) for row in rows}) != len(expected):
        raise ValueError(f'Evaluation must contain {len(expected)} unique image IDs')
    for index, (row, source) in enumerate(zip(rows, expected)):
        if (int(row['idx']) != index or int(row['img_id']) != int(source['img_id']) or
                int(row['step']) != step or row['set'] != set_name or
                (row['char'], row['script'], row['calligrapher']) !=
                (source['character'], source['script'], source['calligrapher'])):
            raise ValueError(f'Evaluation row identity/order differs at index {index}')
        if any(not math.isfinite(float(row[key])) for key in METRICS):
            raise ValueError(f'Missing or nonfinite evaluation metric at index {index}')
    return dict(batch_sha256=digest(path),
                summary_sha256=digest(output/'eval_stdskel_summary.csv'))


def align_characters(train_csv, rows, output):
    with Path(train_csv).open(encoding='utf-8-sig', newline='') as stream:
        character_ids = {}
        for row in csv.DictReader(stream):
            character, identity = row['character'], int(row['character_id'])
            if character_ids.setdefault(character, identity) != identity:
                raise ValueError(f'Training character has inconsistent IDs: {character}')
    if len(set(character_ids.values())) != len(character_ids):
        raise ValueError('Training character IDs are not unique across characters')
    next_id = max(character_ids.values()) + 1
    aligned = [dict(row) for row in rows]
    for row in aligned:
        character = row['character']
        if character not in character_ids:
            character_ids[character] = next_id
            next_id += 1
        row['character_id'] = character_ids[character]
    path = output/'validation.csv'
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(aligned)
    remap = output/'char_remap.json'
    save_json(remap, {str(value): value for value in character_ids.values()})
    return path, remap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--csv', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--vae-path', type=Path, default=None)
    parser.add_argument('--no-ema', action='store_true', help='Load online raw weights (delta) instead of EMA')
    parser.add_argument('--no-poster', action='store_true', help='Skip automatic nearest-neighbor poster generation')
    parser.add_argument('--set-name', default='eval200fix', help='Evaluation set name recorded in per-row metrics')
    args = parser.parse_args()
    checkpoint, source, output = args.checkpoint.resolve(), args.csv.resolve(), args.out.resolve()
    marker = json.loads(checkpoint.with_suffix('.pt.done').read_text(encoding='utf-8'))
    if marker['atomic'] is not True or checkpoint.stat().st_size != marker['size']:
        raise ValueError('Checkpoint publication marker or file size is invalid')
    content = source.read_bytes()
    rows = list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))))
    if not rows or len({int(row['img_id']) for row in rows}) != len(rows):
        raise ValueError('Evaluation panel must contain unique image IDs')
    identity = dict(version=1, checkpoint=str(checkpoint), checkpoint_sha256=marker['sha256'],
                    checkpoint_size=marker['size'], step=int(marker['step']),
                    source_csv=str(source), source_csv_sha256=hashlib.sha256(content).hexdigest(),
                    n=len(rows), device=torch.cuda.get_device_name(0), ema=not args.no_ema, sampler='heun', steps=50, cfg=1.,
                    eval_batch=16, noise='unchanged official fixed_eval_noise from source row order')
    identity['set_name'] = args.set_name
    if args.vae_path is not None:
        identity['vae_path'] = str(args.vae_path.resolve())
    done = output/'complete.json'
    if done.is_file():
        report = json.loads(done.read_text(encoding='utf-8'))
        if report['identity'] != identity or report['metrics'] != validate_metrics(output, rows, identity['step'], args.set_name):
            raise ValueError('Completed evaluation identity or metrics content has changed')
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
        return
    output.mkdir(parents=True, exist_ok=True)
    request = output/'request.json'
    if request.is_file() and json.loads(request.read_text(encoding='utf-8')) != identity:
        raise ValueError('Evaluation directory belongs to another checkpoint or source CSV')
    if not request.is_file() and (output/'eval_stdskel_batch.csv').exists():
        raise FileExistsError('Unbound prior evaluation output exists; use a new directory')
    save_json(request, identity)

    from src.unet.io import evaluate, load
    torch.set_num_threads(8)
    gpu_name = torch.cuda.get_device_name(0)
    if '3090' not in gpu_name and '4090' not in gpu_name:
        raise ValueError(f'Unsupported evaluation GPU: {gpu_name}')
    model, config, state = load(str(checkpoint), 'cuda', use_ema=not args.no_ema)
    if int(state['train_steps']) != identity['step']:
        raise ValueError('Checkpoint state step disagrees with publication marker')
    aligned_csv, remap = align_characters(config.data_csv, rows, output)
    vae_override = str(args.vae_path.resolve()) if args.vae_path is not None else config.vae_path
    config = replace(config, eval_csv=str(aligned_csv), char_remap_json=str(remap),
                     vae_path=vae_override, eval_steps=50, eval_batch=16, output=str(output))
    model.eval().requires_grad_(False)
    with torch.inference_mode():
        result = evaluate(model, config, identity['step'], str(output), use_ema=not args.no_ema,
                          in_mem_eval_poster=not args.no_poster, eval_set_name=args.set_name)
    report = dict(identity=identity, metrics=validate_metrics(output, rows, identity['step'], args.set_name), result=result)
    save_json(done, report)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
