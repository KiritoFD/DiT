"""Independent PP-OCRv5 server recognition and conservative two-model triage."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps
import torch  # preload the existing CUDA 11.8/cuDNN libraries before ONNX Runtime
import onnxruntime as ort
from opencc import OpenCC


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def load_views(row):
    try:
        with Image.open(row['path']) as image:
            raw = image.convert('RGB')
            gray = ImageOps.autocontrast(image.convert('L'))
            a = np.asarray(gray)
            border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
            if np.median(border) < 128:
                gray = ImageOps.invert(gray)
            a = np.asarray(gray)
            hist = np.bincount(a.ravel(), minlength=256).astype(float)
            prob = hist / hist.sum()
            omega = np.cumsum(prob)
            mu = np.cumsum(prob * np.arange(256))
            variance = (mu[-1] * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
            threshold = int(variance.argmax())
            binary = Image.fromarray(np.where(a > threshold, 255, 0).astype('uint8'))
            views = []
            for im in [raw, gray.convert('RGB'), binary.convert('RGB')]:
                w = min(320, max(1, math.ceil(48 * im.width / im.height)))
                im = im.resize((w, 48), Image.Resampling.BILINEAR)
                # Paddle/RapidOCR: BGR, aspect resize, normalized-zero right padding.
                array = np.asarray(im, dtype=np.float32)[:, :, ::-1].transpose(2, 0, 1) / 127.5 - 1
                padded = np.zeros((3, 48, 320), dtype=np.float32)
                padded[:, :, :w] = array
                views.append(padded)
        return row, views, ''
    except Exception as exc:
        return row, None, repr(exc)


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.model), sess_options=opts,
        providers=[('CUDAExecutionProvider', {'use_tf32': '0'}), 'CPUExecutionProvider'])
    assert session.get_providers()[0] == 'CUDAExecutionProvider', session.get_providers()
    metadata = session.get_modelmeta().custom_metadata_map
    assert 'character' in metadata, list(metadata)
    chars = ['<blank>'] + metadata['character'].splitlines() + [' ']
    input_name = session.get_inputs()[0].name
    print('MODEL', session.get_inputs()[0].shape, session.get_outputs()[0].shape,
          'dict', len(chars), 'metadata', list(metadata), flush=True)
    normalize = OpenCC('t2s').convert
    with args.input.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        base_fields = reader.fieldnames
        rows = list(reader)
    assert len(rows) == 17826
    protocol = dict(model='PP-OCRv5 server recognition, RapidAI ONNX export',
        sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        source='https://github.com/RapidAI/RapidOCR/blob/main/python/rapidocr/default_models.yaml',
        provider=session.get_providers(), runtime=ort.__version__, classes=len(chars),
        input='BGR; aspect ratio resize height48/width<=320; bilinear; normalized-zero pad to320; [-1,1]',
        decoding='full CTC greedy output, no first-character truncation',
        views=['raw', 'autocontrast_gray_polarity_normalized', 'otsu_binary_polarity_normalized'],
        consensus='at least two views, full output exactly one character, each confidence>=0.90',
        normalization='OpenCC t2s, matching any original label',
        warning='Agreement prioritizes review; it does not prove label error. No original labels modified.')
    save(args.output / 'protocol.json', protocol)
    fields = base_fields + ['second_raw', 'second_gray', 'second_binary', 'second_confidences',
                            'second_consensus', 'consensus_views', 'secondary_category', 'secondary_error']
    journal = args.output / 'predictions.csv'
    done = set()
    counts = Counter()
    authors = defaultdict(Counter)
    if journal.exists():
        with journal.open('rb+') as f:
            f.seek(0, 2)
            length = f.tell()
            f.seek(max(0, length - 65536))
            tail = f.read()
            if tail and not tail.endswith(b'\n'):
                end = tail.rfind(b'\n')
                if end < 0:
                    raise RuntimeError('Cannot recover partial CSV record')
                f.truncate(max(0, length - 65536) + end + 1)
        with journal.open(encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                done.add(r['path'])
                counts[r['secondary_category']] += 1
                authors[r['author']][r['secondary_category']] += 1
    pending = [r for r in rows if r['path'] not in done]
    pending.sort(key=lambda r: os.stat(r['path']).st_ino)
    is_new = not journal.exists() or journal.stat().st_size == 0
    started = time.time()
    initial = len(done)
    processed = initial
    with journal.open('a', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if is_new:
            writer.writeheader()

        def status(state='running'):
            f.flush()
            result = dict(state=state, processed=processed, total=len(rows),
                          elapsed_seconds=round(time.time() - started, 2),
                          batch_images=args.batch, batch_views=args.batch * 3,
                          images_per_second=round((processed - initial) / max(time.time() - started, .001), 2), categories=dict(counts),
                          by_author={k: dict(v) for k, v in authors.items()})
            save(args.output / 'status.json', result)
            if state == 'complete':
                save(args.output / 'summary.json', result)
            return result

        def decode(output):
            assert output.shape[-1] == len(chars), (output.shape, len(chars))
            indices = output.argmax(-1)
            probabilities = output.max(-1)
            results = []
            for ids, probs in zip(indices, probabilities):
                text, scores, previous = [], [], -1
                for index, prob in zip(ids, probs):
                    if index != 0 and index != previous:
                        text.append(chars[index])
                        scores.append(float(prob))
                    previous = index
                results.append((''.join(text), float(np.mean(scores)) if scores else 0.))
            return results

        def consume(batch):
            nonlocal processed
            good = [item for item in batch if not item[2]]
            predictions = decode(session.run(None, {input_name: np.stack([view for _, views, _ in good for view in views])})[0]) if good else []
            cursor = 0
            for row, views, error in batch:
                result = dict(row)
                if error:
                    result.update(secondary_category='read_error', secondary_error=error)
                else:
                    pred = predictions[cursor:cursor + 3]
                    cursor += 3
                    votes = Counter(normalize(text) for text, conf in pred if len(text) == 1 and conf >= .9)
                    consensus, votes_n = votes.most_common(1)[0] if votes else ('', 0)
                    labels = {normalize(label) for label in json.loads(row['labels'])}
                    first = normalize(row['prediction'])
                    if first in labels:
                        category = 'equivalent_original_label'
                    elif votes_n >= 2 and consensus in labels:
                        category = 'secondary_supports_original'
                    elif votes_n >= 2 and consensus == first:
                        category = 'two_models_agree_change'
                    elif votes_n >= 2:
                        category = 'models_disagree'
                    else:
                        category = 'secondary_uncertain'
                    result.update(second_raw=pred[0][0], second_gray=pred[1][0], second_binary=pred[2][0],
                                  second_confidences=json.dumps([v[1] for v in pred]), second_consensus=consensus,
                                  consensus_views=votes_n, secondary_category=category, secondary_error='')
                writer.writerow(result)
                counts[result['secondary_category']] += 1
                authors[row['author']][result['secondary_category']] += 1
                processed += 1
            if processed % 256 < args.batch:
                print(json.dumps(status(), ensure_ascii=False), flush=True)

        status()
        with ThreadPoolExecutor(max_workers=16) as pool:
            batch = []
            for item in pool.map(load_views, pending):
                batch.append(item)
                if len(batch) == args.batch:
                    consume(batch)
                    batch.clear()
            if batch:
                consume(batch)
        assert processed == len(rows)
        status('finalizing')
    handles = {}
    writers = {}
    try:
        with journal.open(encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                category = r['secondary_category']
                if category not in handles:
                    handles[category] = (args.output / (category + '.csv')).open('w', encoding='utf-8-sig', newline='')
                    writers[category] = csv.DictWriter(handles[category], fieldnames=fields)
                    writers[category].writeheader()
                writers[category].writerow(r)
    finally:
        for handle in handles.values():
            handle.close()
    result = dict(state='complete', processed=processed, total=len(rows), categories=dict(counts),
                  by_author={k: dict(v) for k, v in authors.items()}, elapsed_seconds=round(time.time() - started, 2))
    save(args.output / 'summary.json', result)
    save(args.output / 'status.json', result)
    print('COMPLETE', processed, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=128)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as exc:
        args.output.mkdir(parents=True, exist_ok=True)
        save(args.output / 'status.json', dict(state='failed', error=repr(exc)))
        raise
