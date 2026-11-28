"""Original label + Duguang + independent PP-OCRv5 exact-character intersection."""
from pathlib import Path
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np
from PIL import Image, ImageOps
import torch  # Preload the existing CUDA/cuDNN DLLs; no package changes.
import onnxruntime as ort
from audit import read_csv, write_json

JDJ = Path('/root/Workspace/jdj')


def images(row):
    try:
        with Image.open(row['path']) as image:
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
            variance = (mu[-1]*omega-mu)**2 / np.maximum(omega*(1-omega), 1e-12)
            binary = Image.fromarray(np.where(a > variance.argmax(), 255, 0).astype('uint8'))
            rgb = image.convert('RGB')
            rgb.thumbnail((128, 128))
            colors = np.asarray(rgb, dtype=np.int16)
            red = ((colors[:, :, 0] > colors[:, :, 1] + 35)
                   & (colors[:, :, 0] > colors[:, :, 2] + 35))
            views = []
            for view in (gray, binary):
                width = min(320, max(1, math.ceil(48 * view.width / view.height)))
                resized = view.convert('RGB').resize((width, 48), Image.Resampling.BILINEAR)
                data = np.asarray(resized, dtype=np.float32)[:, :, ::-1].transpose(2, 0, 1)/127.5-1
                padded = np.zeros((3, 48, 320), dtype=np.float32)
                padded[:, :, :width] = data
                views.append(padded)
        return row, views, float(red.mean()), ''
    except Exception as exc:
        return row, [], 0., repr(exc)


def decode(indices, probabilities, chars):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=128)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    all_rows = read_csv(JDJ / 'ocr_duguang/full/predictions.csv')
    rows = [r for r in all_rows if r['prediction'] in json.loads(r['labels']) and not r['error']
            and not any('草' in s for s in json.loads(r['script']))]
    del all_rows
    # Interleave writers, so partial progress is not dominated by a single writer.
    groups = defaultdict(list)
    for row in rows:
        groups[row['author']].append(row)
    rows = [group[i] for i in range(max(map(len, groups.values()))) for group in groups.values() if i < len(group)]
    journal = args.output / 'pp_predictions.csv'
    eligible = {r['relative_path'] for r in rows}
    done = set()
    counters = defaultdict(Counter)

    def count(row):
        counters[row['author']]['processed'] += 1
        for key in ('exact_gray', 'exact_both', 'strict_high_confidence'):
            counters[row['author']][key] += int(row.get(key, 0))

    if journal.exists():
        with journal.open(encoding='utf-8') as handle:
            for row in csv.DictReader(handle):
                if row['relative_path'] not in eligible:
                    continue
                done.add(row['relative_path'])
                count(row)
    pending = [r for r in rows if r['relative_path'] not in done]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    providers = [('CUDAExecutionProvider', {'use_tf32': '0'}), 'CPUExecutionProvider']
    model = JDJ / 'ocr_secondary/assets/pp_compact.onnx'
    session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
    assert session.get_providers()[0] == 'CUDAExecutionProvider'
    chars = ['<blank>'] + session.get_modelmeta().custom_metadata_map['character'].splitlines() + [' ']
    input_name = session.get_inputs()[0].name
    fields = ['relative_path', 'author', 'prediction', 'duguang_confidence', 'duguang_margin',
              'pp_gray', 'pp_gray_confidence', 'pp_binary', 'pp_binary_confidence',
              'exact_gray', 'exact_both', 'strict_high_confidence', 'red_fraction', 'error']
    started = time.monotonic()
    processed = len(done)
    verified = False
    write_json(args.output / 'protocol.json', dict(
        selection='non-cursive only; original historical label array contains literal Duguang prediction',
        cursive_policy='no new OCR; retain existing labels; OCR agreement does not gate cursive training data',
        original_candidates=len(rows), models=['duguang_ft_ext.pt', 'PP-OCRv5 server ONNX'],
        matching='literal Unicode equality; no simplified/traditional normalization',
        pp_views=['autocontrast grayscale with polarity correction', 'Otsu binary with polarity correction'],
        exact_gray='original == Duguang == PP grayscale; no confidence threshold',
        exact_both='original == Duguang == PP grayscale == PP binary; no confidence threshold',
        strict='exact_both; Duguang confidence>=0.90 margin>=0.50; both PP confidence>=0.90',
        old_label_edits='previous consensus relabels are not treated as original-label agreement',
        onnx_output='same network; ArgMax and ReduceMax executed on GPU; first batch checked against original',
        source_csv_sha256=hashlib.sha256((JDJ/'ocr_duguang/full/predictions.csv').read_bytes()).hexdigest()))
    with journal.open('a', newline='', encoding='utf-8') as handle, ThreadPoolExecutor(max_workers=12) as pool:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not done:
            writer.writeheader()
        for start in range(0, len(pending), args.batch):
            incoming = list(pool.map(images, pending[start:start+args.batch]))
            good = [r for r in incoming if not r[3]]
            if good:
                batch = np.stack([view for _, views, _, _ in good for view in views])
                indices, scores = session.run(None, {input_name: batch})
                if not verified:
                    original = ort.InferenceSession(str(JDJ/'ocr_secondary/assets/ch_PP-OCRv5_rec_server.onnx'),
                                                    sess_options=options, providers=providers)
                    logits = original.run(None, {original.get_inputs()[0].name: batch[:4]})[0]
                    compact_ids, compact_scores = session.run(None, {input_name: batch[:4]})
                    assert np.array_equal(compact_ids, logits.argmax(-1))
                    assert np.allclose(compact_scores, logits.max(-1), rtol=1e-5, atol=1e-6)
                    write_json(args.output/'compact_parity.json', dict(images=4, exact_argmax=True,
                        score_max_abs=float(np.max(np.abs(compact_scores-logits.max(-1))))))
                    del original, logits
                    verified = True
                predictions = iter(decode(indices, scores, chars))
            for row, views, red, error in incoming:
                result = dict(relative_path=row['relative_path'], author=row['author'],
                    prediction=row['prediction'], duguang_confidence=row['confidence'],
                    duguang_margin=row['margin'], red_fraction=red, error=error,
                    exact_gray=0, exact_both=0, strict_high_confidence=0)
                if not error:
                    gray, binary = next(predictions), next(predictions)
                    same = gray[0] == row['prediction']
                    both = same and binary[0] == row['prediction']
                    strict = both and min(gray[1],binary[1],float(row['confidence'])) >= .9 and float(row['margin']) >= .5
                    result.update(pp_gray=gray[0], pp_gray_confidence=gray[1], pp_binary=binary[0],
                        pp_binary_confidence=binary[1], exact_gray=int(same), exact_both=int(both),
                        strict_high_confidence=int(strict))
                writer.writerow(result)
                count(result)
            handle.flush()
            processed += len(incoming)
            seconds = time.monotonic()-started
            speed = (processed-len(done))/seconds
            totals = dict(sum(counters.values(), Counter()))
            status = dict(state='running', processed=processed, total=len(rows), seconds=seconds,
                          images_per_second=speed, eta_seconds=(len(rows)-processed)/speed,
                          totals=totals, by_author={k:dict(v) for k,v in counters.items()}, batch=args.batch)
            write_json(args.output/'status.json',status)
            if processed % (args.batch*8) == 0:
                print(json.dumps({k:v for k,v in status.items() if k!='by_author'}),flush=True)
    status.update(state='complete')
    write_json(args.output/'status.json',status)
    write_json(args.output/'summary.json',status)
    print(json.dumps(status,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
