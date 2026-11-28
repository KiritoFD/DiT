"""Overwrite exported labels selected by dual-OCR consensus, retaining CSV schema."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    with args.candidates.open(encoding='utf-8-sig', newline='') as f:
        candidates = list(csv.DictReader(f))
    replacements = {}
    for row in candidates:
        assert row['secondary_category'] == 'two_models_agree_change'
        assert int(row['consensus_views']) >= 2
        assert len(row['prediction']) == 1
        assert row['prediction'] not in json.loads(row['labels'])
        assert row['path'] not in replacements
        replacements[row['path']] = row['prediction']
    assert len(replacements) == 3690
    temporary = args.csv.with_suffix('.relabel.tmp')
    seen = set()
    changed = Counter()
    total = 0
    with args.csv.open(encoding='utf-8-sig', newline='') as source, temporary.open('w', encoding='utf-8-sig', newline='') as target:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            path = row['path']
            if path in replacements:
                assert path not in seen
                seen.add(path)
                value = json.dumps([replacements[path]], ensure_ascii=False)
                if json.loads(row['char']) != [replacements[path]]:
                    row['char'] = value
                    changed[row['author']] += 1
            writer.writerow(row)
            total += 1
    assert len(seen) == len(replacements)
    assert total == 306657
    temporary.replace(args.csv)
    verified = 0
    with args.csv.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row['path'] in replacements:
                assert json.loads(row['char']) == [replacements[row['path']]]
                verified += 1
    assert verified == 3690
    result = dict(state='complete', csv=str(args.csv), total_images=total,
                  selected=3690, changed=sum(changed.values()), by_author=dict(changed),
                  label_source='Duguang single-character prediction; PP-OCRv5 consensus matches after t2s normalization',
                  csv_sha256=hashlib.sha256(args.csv.read_bytes()).hexdigest())
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
