"""Evaluate one S4 checkpoint on CPU cores of the 3090 host."""
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    marker = args.checkpoint.with_suffix('.pt.done')
    if not args.checkpoint.is_file() or not marker.is_file():
        raise FileNotFoundError(f'Checkpoint is not fully published: {args.checkpoint}')
    record = json.loads(marker.read_text(encoding='utf-8'))
    if record.get('atomic') is not True:
        raise ValueError(f'Checkpoint marker is not atomic: {record}')

    from src.unet.io import evaluate, load
    torch.set_num_threads(8)
    model, config, state = load(str(args.checkpoint), 'cpu', use_ema=True)
    with Path(config.data_csv).open(encoding='utf-8-sig', newline='') as stream:
        character_ids = {row['character']: int(row['character_id'])
                         for row in csv.DictReader(stream)}
    with args.csv.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
        fields = list(rows[0]) if rows else []
    if not rows:
        raise ValueError(f'Evaluation CSV is empty: {args.csv}')
    next_id = max(character_ids.values()) + 1
    for row in rows:
        character = row['character']
        if character not in character_ids:
            character_ids[character] = next_id
            next_id += 1
        row['character_id'] = character_ids[character]
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'complete.json').is_file():
        raise FileExistsError(f'Evaluation is already complete: {args.out}')
    aligned_csv = args.out / 'validation.csv'
    with aligned_csv.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    remap_path = args.out / 'char_remap.json'
    remap_path.write_text(json.dumps({str(value): value for value in character_ids.values()}),
                          encoding='utf-8')
    config = replace(config, eval_csv=str(aligned_csv), char_remap_json=str(remap_path),
                     eval_batch=8, output=str(args.out))
    from tools.cpu_eval.parallel import install
    install(args.checkpoint, args.out)
    with torch.inference_mode():
        result = evaluate(model, config, int(state['train_steps']), str(args.out), use_ema=True)
    report = dict(checkpoint=str(args.checkpoint), step=int(state['train_steps']),
                  device='cpu_parallel_on_3090_host', n=len(rows), result=result)
    (args.out / 'complete.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                            encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
