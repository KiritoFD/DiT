"""Summarize a finished audit and collect a reproducible review sample."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import shutil
import sys

root = Path(sys.argv[1])
status = json.loads((root / 'status.json').read_text(encoding='utf-8'))
assert status['state'] == 'complete', status['state']
counts = Counter()
authors = defaultdict(Counter)
scripts = defaultdict(Counter)
samples = defaultdict(list)
rng = random.Random(20261127)
seen = set()
with (root / 'predictions.csv').open(encoding='utf-8-sig', newline='') as f:
    for row in csv.DictReader(f):
        assert row['path'] not in seen, row['path']
        seen.add(row['path'])
        category = row['category']
        counts[category] += 1
        authors[row['author']][category] += 1
        scripts['/'.join(json.loads(row['script']))][category] += 1
        if category == 'high_confidence_suspect':
            pool = samples[row['author']]
            n = authors[row['author']][category]
            if len(pool) < 4:
                pool.append(row)
            else:
                slot = rng.randrange(n)
                if slot < 4:
                    pool[slot] = row
assert len(seen) == status['total'], (len(seen), status['total'])
records = []
for author, pool in samples.items():
    for i, row in enumerate(pool):
        dest = root / 'review_samples' / author / ('%02d.png' % i)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(row['path'], dest)
        records.append(dict(row, review_sample=str(dest)))
(root / 'review_samples.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
result = dict(total=len(seen), categories=dict(counts), by_author={k: dict(v) for k, v in authors.items()},
              by_script={k: dict(v) for k, v in scripts.items()},
              ordinary_disagreement=counts['disagreement'], high_confidence_suspects=counts['high_confidence_suspect'],
              all_disagreements=counts['disagreement'] + counts['high_confidence_suspect'])
(root / 'audit_summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(result, ensure_ascii=False))
