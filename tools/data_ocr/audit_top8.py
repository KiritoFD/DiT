"""Historical Duguang OCR label audit with exact-width batching and resumable CSV."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from duguang_model import DuguangOCR


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def identity(batch):
    return batch


class Images(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        try:
            with Image.open(row['path']) as image:
                image = image.convert('L')
                w, h = image.size
                width = int(np.clip(round(32 * w / h), 16, 320))
                array = np.asarray(image.resize((width, 32), Image.Resampling.BICUBIC), dtype=np.float32)
            # NumPy crosses workers as bytes, avoiding one shared-memory FD per image.
            return row, (array / 127.5 - 1)[None], ''
        except Exception as exc:
            return row, None, repr(exc)


@torch.inference_mode()
def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), 'CUDA required'
    vocab = (args.assets / 'vocab.txt').read_text(encoding='utf-8').splitlines()
    vocab = [v.strip() for v in vocab]
    char_to_id = {v: i + 1 for i, v in enumerate(vocab)}
    id_to_char = ['<blank>'] + vocab
    model = DuguangOCR(vocab_size=len(vocab) + 1)
    checkpoint = torch.load(args.assets / 'duguang_ft_ext.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    model = model.cuda().eval().requires_grad_(False)
    with args.csv.open(encoding='utf-8-sig', newline='') as f:
        records = list(csv.DictReader(f))
    if args.limit:
        # Interleave authors in a bounded smoke run instead of checking only the first author.
        groups = defaultdict(list)
        for row in records:
            groups[row['author']].append(row)
        records = [group[i] for i in range(args.limit) for group in groups.values() if i < len(group)][:args.limit]
    protocol = dict(model='duguang_ft_ext.pt', classes=len(id_to_char), strict=True,
                    weight_sha256=hashlib.sha256((args.assets / 'duguang_ft_ext.pt').read_bytes()).hexdigest(),
                    vocab_sha256=hashlib.sha256((args.assets / 'vocab.txt').read_bytes()).hexdigest(),
                    input='gray; bicubic; height32; aspect width clipped16..320; [-1,1]',
                    decoding='maximum raw-logit timestep -> softmax -> top5; FP32; TF32 disabled',
                    batching='exact width buckets; no padding',
                    matching='exact match to any character annotation; no simplified/traditional conversion',
                    suspect_rule='covered label; top1 mismatch; confidence>=0.9; top1-top2>=0.5; no label in top5',
                    caveat='OCR disagreement is not confirmed label error; softmax confidence is uncalibrated',
                    source_csv=str(args.csv), total=len(records), torch=torch.__version__)
    save(args.output / 'protocol.json', protocol)
    fields = ['path', 'relative_path', 'source_path', 'author', 'labels', 'script', 'works',
              'prediction', 'confidence', 'margin', 'top5', 'label_in_vocab', 'top1_match',
              'top5_match', 'category', 'error']
    journal = args.output / 'predictions.csv'
    done = set()
    stats = defaultdict(Counter)

    def count(rec):
        stats[rec['author']][rec['category']] += 1

    if journal.exists():
        # A terminated process can leave one incomplete buffered record.
        with journal.open('rb+') as f:
            f.seek(0, 2)
            length = f.tell()
            f.seek(max(0, length - 65536))
            tail = f.read()
            if tail and not tail.endswith(b'\n'):
                end = tail.rfind(b'\n')
                if end < 0:
                    raise RuntimeError('Cannot recover CSV tail')
                f.truncate(max(0, length - 65536) + end + 1)
        repeated_header = False
        with journal.open(encoding='utf-8-sig', newline='') as f:
            for rec in csv.DictReader(f):
                if rec['path'] == 'path':
                    repeated_header = True
                    continue
                done.add(rec['path'])
                count(rec)
        if repeated_header:
            clean = journal.with_suffix('.clean')
            with journal.open(encoding='utf-8-sig', newline='') as source, clean.open('w', encoding='utf-8-sig', newline='') as target:
                clean_writer = csv.DictWriter(target, fieldnames=fields)
                clean_writer.writeheader()
                clean_writer.writerows(r for r in csv.DictReader(source) if r['path'] != 'path')
            clean.replace(journal)
    pending = [r for r in records if r['path'] not in done]
    # Inode order reduces seeks when reading this HDD-backed small-file dataset.
    def disk_order(row):
        try:
            st = os.stat(row['path'])
            return st.st_dev, st.st_ino
        except OSError:
            return -1, -1
    pending.sort(key=disk_order)
    started = time.time()
    processed = len(done)
    initial = processed
    new_journal = not journal.exists() or journal.stat().st_size == 0
    log = journal.open('a', encoding='utf-8-sig', newline='')
    writer = csv.DictWriter(log, fieldnames=fields)
    if new_journal:
        writer.writeheader()

    def status(state='running'):
        log.flush()
        elapsed = time.time() - started
        result = dict(state=state, processed=processed, total=len(records), elapsed_seconds=round(elapsed, 2),
                      images_per_second=round((processed - initial) / max(elapsed, .001), 2),
                      by_author={k: dict(v) for k, v in stats.items()},
                      totals=dict(sum(stats.values(), Counter())))
        save(args.output / 'status.json', result)
        if state == 'complete':
            save(args.output / 'summary.json', result)
        return result

    def emit(row, **values):
        nonlocal processed
        rec = {k: row[k] for k in ['path', 'relative_path', 'source_path', 'author', 'script', 'works']}
        rec.update(labels=row['char'], **values)
        writer.writerow(rec)
        count(rec)
        processed += 1
        if processed % 1000 == 0:
            print(json.dumps(status(), ensure_ascii=False), flush=True)

    def infer(batch):
        x = torch.from_numpy(np.stack([v[1] for v in batch])).cuda()
        logits = model(x).float()
        peak = logits.amax(-1).argmax(-1)
        probabilities = logits[torch.arange(len(batch), device='cuda'), peak].softmax(-1)
        scores, indices = probabilities.topk(5, dim=-1)
        scores, indices = scores.cpu().tolist(), indices.cpu().tolist()
        for (row, _, _), probs, ids in zip(batch, scores, indices):
            labels = json.loads(row['char'])
            predictions = [id_to_char[i] for i in ids]
            covered = any(label in char_to_id for label in labels)
            match = predictions[0] in labels
            top5 = bool(set(predictions) & set(labels))
            margin = probs[0] - probs[1]
            if not covered:
                category = 'out_of_vocab'
            elif match:
                category = 'match'
            elif probs[0] >= .9 and margin >= .5 and not top5:
                category = 'high_confidence_suspect'
            else:
                category = 'disagreement'
            emit(row, prediction=predictions[0], confidence=probs[0], margin=margin,
                 top5=json.dumps(predictions, ensure_ascii=False), label_in_vocab=int(covered),
                 top1_match=int(match), top5_match=int(top5), category=category, error='')

    status()
    loader = DataLoader(Images(pending), batch_size=128, num_workers=args.workers,
                        collate_fn=identity, prefetch_factor=2)
    buckets = defaultdict(list)
    for incoming in loader:
        for item in incoming:
            row, tensor, error = item
            if error:
                emit(row, category='read_error', error=error)
                continue
            bucket = buckets[tensor.shape[-1]]
            bucket.append(item)
            if len(bucket) >= args.batch:
                infer(bucket)
                bucket.clear()
    for bucket in buckets.values():
        if bucket:
            infer(bucket)
    assert processed == len(records), (processed, len(records))
    status('complete')
    log.close()
    with journal.open(encoding='utf-8-sig', newline='') as source:
        with (args.output / 'suspects.csv').open('w', encoding='utf-8-sig', newline='') as target:
            out = csv.DictWriter(target, fieldnames=fields)
            out.writeheader()
            out.writerows(r for r in csv.DictReader(source) if r['category'] == 'high_confidence_suspect')
    print('COMPLETE', processed, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as exc:
        args.output.mkdir(parents=True, exist_ok=True)
        save(args.output / 'status.json', dict(state='failed', error=repr(exc)))
        raise
