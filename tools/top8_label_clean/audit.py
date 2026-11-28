"""Prepare a current-label manifest by joining existing metadata and OCR artifacts."""
from pathlib import Path
import argparse
import collections
import csv
import hashlib
import json
import time


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def main():
    from opencc import OpenCC
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    repo = Path('/root/Workspace/DiT')
    jdj = repo.parent / 'jdj'
    source = repo / 'assets/top8_merged_20261127/train_merged.csv'
    train = read_csv(source)
    raw = {r['relative_path']: r for r in read_csv(jdj / 'top8_images_20261127/images.csv')}
    primary = {r['relative_path']: {k: r[k] for k in ('prediction', 'confidence', 'margin', 'top5', 'category')}
               for r in read_csv(jdj / 'ocr_duguang/full/predictions.csv')}
    secondary = {r['relative_path']: {k: r[k] for k in (
        'second_raw', 'second_gray', 'second_binary', 'second_confidences',
        'second_consensus', 'consensus_views', 'secondary_category')}
        for r in read_csv(jdj / 'ocr_secondary/full/predictions.csv')}
    groups = collections.defaultdict(list)
    for relative, row in raw.items():
        groups[row['source_path']].append(row)
    conflicting = {relative for group in groups.values()
                   if len({r['author'] for r in group}) > 1
                   for relative in [r['relative_path'] for r in group]}
    t2s, s2t = OpenCC('t2s').convert, OpenCC('s2t').convert
    metadata = out / 'metadata.jsonl'
    with metadata.open('w', encoding='utf-8') as handle:
        for row in train:
            record = dict(train=row, is_new=row['source'] == 'jdj_bc20261127_crop')
            image_path = Path(row['image_path'])
            record['image_path'] = str(image_path if image_path.is_absolute() else repo / image_path)
            if record['is_new']:
                relative = str(image_path.relative_to(jdj / 'top8_binary_clean_256_crop'))
                original = raw[relative]
                labels = json.loads(original['char'])
                record.update(relative_path=relative, raw=original, primary=primary[relative],
                              secondary=secondary.get(relative), writer_conflict=relative in conflicting)
            else:
                labels = [row['character']]
                record.update(relative_path=row['image_path'], raw=None, primary=None,
                              secondary=None, writer_conflict=False)
            candidates = set(labels + [row['character']])
            candidates |= {s2t(c) for c in candidates} | {t2s(c) for c in candidates}
            record['candidates'] = sorted(c for c in candidates if len(c) == 1)
            record['normalized'] = {c: t2s(c) for c in record['candidates']}
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    write_json(out / 'audit_status.json', dict(state='prepared', rows=len(train),
               writer_conflict_rows=sum(r['source'] == 'jdj_bc20261127_crop' and
                   str(Path(r['image_path']).relative_to(jdj/'top8_binary_clean_256_crop')) in conflicting
                   for r in train), source_csv=str(source),
               source_csv_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
               metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),
               timestamp=time.strftime('%Y-%m-%d %H:%M:%S %z')))
    print((out / 'audit_status.json').read_text(), flush=True)


if __name__ == '__main__':
    main()
