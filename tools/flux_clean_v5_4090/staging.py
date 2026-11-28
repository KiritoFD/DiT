"""Package the audited train split and verify the received images without changing sources."""
import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def pack():
    root = Path('/root/Workspace/DiT/assets/top8_clean_v5_final2_20261128')
    out = Path('/root/Workspace/DiT/assets/flux_clean_v5_4090_transfer')
    out.mkdir(exist_ok=True)
    rows = list(csv.DictReader((root/'train.csv').open(encoding='utf-8-sig')))
    verification = json.loads((root/'verification.json').read_text())
    assert len(rows) == 124486 and len({r['img_id'] for r in rows}) == len(rows)
    assert sha(root/'train.csv') == verification['manifest_sha256']['train.csv']
    cache = Path('/root/Workspace/jdj/flux_clean/output/uniform_prompt_experiment/uniform_prompt_embeds.pt')
    archive = out/'clean_train_and_conditioning.tar.gz'
    with tarfile.open(archive, 'w:gz', compresslevel=1) as tar:
        for name in ('train.csv', 'summary.json', 'verification.json'):
            tar.add(root/name, arcname='metadata/'+name)
        tar.add(cache, arcname='conditioning/uniform_prompt_embeds.pt')
        for i, r in enumerate(rows):
            assert r['disposition'] == 'train' and not r['review_flags'] and not r['reject_reasons']
            relative = Path(r['relative_path'])
            assert relative.parts[0] == 'train' and '..' not in relative.parts
            tar.add(r['image_path'], arcname='images/'+relative.as_posix(), recursive=False)
            if (i+1) % 20000 == 0:
                print(f'packed {i+1}/{len(rows)}', flush=True)
    manifest = dict(rows=len(rows), archive=archive.name, bytes=archive.stat().st_size,
                    sha256=sha(archive), source_csv_sha256=sha(root/'train.csv'),
                    prompt_cache_sha256=sha(cache), source=str(root))
    (out/'transfer.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest), flush=True)


def receive(root):
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from PIL import Image
    manifest = json.loads((root/'setup/transfer.json').read_text())
    archive = root/'setup'/manifest['archive']
    assert sha(archive) == manifest['sha256'], 'Transfer checksum mismatch'
    target = root/'input'
    target.mkdir(exist_ok=True)
    with tarfile.open(archive) as tar:
        # Archive is produced by pack(); restrict extraction to this destination.
        for member in tar:
            assert member.isfile() and not member.issym() and not member.islnk()
            path = (target/member.name).resolve()
            assert path.is_relative_to(target.resolve())
            tar.extract(member, target)
    source_csv = target/'metadata/train.csv'
    assert sha(source_csv) == manifest['source_csv_sha256']
    assert sha(target/'conditioning/uniform_prompt_embeds.pt') == manifest['prompt_cache_sha256']
    with source_csv.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    assert len(rows) == manifest['rows'] == 124486

    def verify(row):
        path = target/'images'/row['relative_path']
        with Image.open(path) as im:
            array = np.asarray(im.convert('L'))
        pixel_hash = hashlib.sha256(str(array.shape).encode()+array.tobytes()).hexdigest()
        assert pixel_hash == row['pixel_sha256'], path
        row['image_path'] = str(path)
        return row

    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(verify, rows))
    assert sum(1 for _ in (target/'images').rglob('*.png')) == len(rows)
    with (target/'train.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    result = dict(rows=len(rows), pixel_hash_verified=len(rows),
                  archive_sha256=manifest['sha256'], input_csv_sha256=sha(target/'train.csv'))
    (root/'setup/transfer_verified.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('pack', 'receive'))
    parser.add_argument('--root', type=Path, default=Path('/root/Workspace/DiT_clean_v5_20261128'))
    args = parser.parse_args()
    pack() if args.mode == 'pack' else receive(args.root)
