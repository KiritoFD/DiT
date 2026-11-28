"""Uniform reservoir sample of the currently reported high-confidence suspects."""
import csv
import json
from pathlib import Path
import random
import shutil
import sys

root = Path(sys.argv[1])
output = Path(sys.argv[2])
output.mkdir(parents=True, exist_ok=False)
rng = random.Random(20261127)
pool = []
total = flagged = 0
with (root / 'predictions.csv').open(encoding='utf-8-sig', newline='') as f:
    for row in csv.DictReader(f):
        if not row.get('error') == '' or not row.get('category'):
            continue
        total += 1
        if row['category'] != 'high_confidence_suspect':
            continue
        flagged += 1
        if len(pool) < 64:
            pool.append(row)
        else:
            slot = rng.randrange(flagged)
            if slot < 64:
                pool[slot] = row
for i, row in enumerate(pool):
    row['review_id'] = i + 1
    shutil.copyfile(row['path'], output / ('%02d.png' % (i + 1)))
(output / 'sample.json').write_text(json.dumps(dict(scanned_rows=total, flagged_population=flagged,
    seed=20261127, sample=pool), ensure_ascii=False, indent=2), encoding='utf-8')
print('snapshot rows', total, 'flagged', flagged, 'sample', len(pool))
