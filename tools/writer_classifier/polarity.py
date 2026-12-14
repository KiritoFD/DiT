"""Add a deterministic border-polarity decision to the classifier source manifest."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest-dir', required=True, type=Path)
    args = parser.parse_args()
    source = args.manifest_dir / 'manifest.csv'
    rows = list(csv.DictReader(source.open(encoding='utf-8-sig', newline='')))
    for row in rows:
        values = []
        for key in ('image_path', 'raw_image_path'):
            path = row[key]
            with Image.open(path) as image:
                pixels = np.asarray(image.convert('L'))
            border = np.concatenate((pixels[:4].reshape(-1), pixels[-4:].reshape(-1),
                                     pixels[:, :4].reshape(-1), pixels[:, -4:].reshape(-1)))
            values.append(str(int(float(np.median(border)) < 128)))
        row['invert_polarity'], row['raw_invert_polarity'] = values
    fields = list(rows[0])
    temporary = source.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    temporary.replace(source)
    digest = __import__('hashlib').sha256(source.read_bytes()).hexdigest()
    protocol = json.loads((args.manifest_dir / 'protocol.json').read_text(encoding='utf-8'))
    protocol['manifest_sha256'] = digest
    protocol['polarity'] = 'median of four 4px borders <128 means invert for classifier view only'
    (args.manifest_dir / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(rows=len(rows), manifest_sha256=digest), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
