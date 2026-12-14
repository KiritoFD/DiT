"""CPU-only literal PP-OCRv5 triage; never edits labels or images."""
import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


def read_manifest(path, allow_cursive=False):
    value = json.loads(path.read_text(encoding='utf-8'))
    rows = value['rows'] if isinstance(value, dict) else value
    required = {'img_id', 'target_path', 'raw_path', 'selected_source', 'character',
                'calligrapher', 'script', 'category'}
    ids = set()
    for row in rows:
        if not required <= set(row):
            raise ValueError(f'Manifest row misses fields: {required-set(row)}')
        image_id = str(row['img_id'])
        if not image_id or image_id in ids:
            raise ValueError(f'Empty or duplicate img_id: {image_id}')
        ids.add(image_id)
        if len(row['character']) != 1 or (not allow_cursive and '草' in row['script']):
            raise ValueError(f'Expected one literal label and an allowed script: {row}')
        if not row['category']:
            raise ValueError(f'Empty audit category: {image_id}')
        for field in ('target_path', 'raw_path', 'selected_source'):
            image_path = row[field]
            if field == 'target_path' and not image_path:
                raise ValueError(f'Every row needs target_path: {image_id}')
            if image_path and not Path(image_path).is_file():
                raise FileNotFoundError(f'{field} for {image_id}: {image_path}')
    if not rows:
        raise ValueError('Manifest is empty')
    return rows


def stage_views(path):
    with Image.open(path) as image:
        gray = ImageOps.autocontrast(image.convert('L'))
    pixels = np.asarray(gray)
    border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    if np.median(border) < 128:
        gray = ImageOps.invert(gray)
    pixels = np.asarray(gray)
    histogram = np.bincount(pixels.ravel(), minlength=256).astype(np.float64)
    probability = histogram / histogram.sum()
    omega = np.cumsum(probability)
    mean = np.cumsum(probability * np.arange(256))
    variance = (mean[-1] * omega - mean) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
    binary = Image.fromarray(np.where(pixels > variance.argmax(), 255, 0).astype(np.uint8))
    views = []
    for image in (gray.convert('RGB'), binary.convert('RGB')):
        width = min(320, max(1, math.ceil(48 * image.width / image.height)))
        resized = image.resize((width, 48), Image.Resampling.BILINEAR)
        bgr = np.asarray(resized, dtype=np.float32)[:, :, ::-1].transpose(2, 0, 1) / 127.5 - 1
        padded = np.zeros((3, 48, 320), dtype=np.float32)
        padded[:, :, :width] = bgr
        views.append(padded)
    return dict(gray=views[0], otsu=views[1])


def decode(ids, scores, characters):
    text, confidence, previous = [], [], -1
    for index, score in zip(ids, scores):
        if index != 0 and index != previous:
            text.append(characters[int(index)])
            confidence.append(float(score))
        previous = int(index)
    value = ''.join(text)
    return value, float(np.mean(confidence)) if value else 0.0


def save_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='output directory; resume-safe')
    parser.add_argument('--stages', nargs='+', choices=('target', 'raw', 'selected_source'),
                        default=('target', 'raw', 'selected_source'))
    parser.add_argument('--smoke-rows', type=int, default=0,
                        help='Process only the first N manifest rows for calibration')
    parser.add_argument('--batch', type=int, default=8, help='OCR views per inference call')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--allow-cursive', action='store_true',
                        help='Include cursive images as low-confidence triage only')
    args = parser.parse_args()
    if args.batch < 1 or args.threads < 1:
        raise ValueError('batch and threads must be positive')
    manifest, model = args.manifest.resolve(), args.model.resolve()
    rows = read_manifest(manifest, allow_cursive=args.allow_cursive)
    if args.smoke_rows:
        rows = rows[:args.smoke_rows]
    manifest_digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    model_size = model.stat().st_size
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = args.threads, 1
    session = ort.InferenceSession(str(model), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    if session.get_providers() != ['CPUExecutionProvider']:
        raise ValueError(f'CPUExecutionProvider required, got {session.get_providers()}')
    inputs, outputs = session.get_inputs(), session.get_outputs()
    compact_ctc = (len(outputs) == 2 and
                   [item.name for item in outputs] == ['ctc_indices', 'ctc_scores'] and
                   [item.type for item in outputs] == ['tensor(int64)', 'tensor(float)'] and
                   all(len(item.shape) == 2 for item in outputs))
    logits_ctc = (len(outputs) == 1 and outputs[0].type == 'tensor(float)' and
                  len(outputs[0].shape) == 3)
    if (len(inputs) != 1 or inputs[0].type != 'tensor(float)' or
            len(inputs[0].shape) != 4 or inputs[0].shape[1:3] != [3, 48] or
            not (compact_ctc or logits_ctc)):
        raise ValueError(f'Unexpected PP-OCRv5 model contract: {inputs}, {outputs}')
    metadata = session.get_modelmeta().custom_metadata_map
    characters = ['<blank>'] + metadata['character'].splitlines() + [' ']
    if len(set(characters)) != len(characters):
        raise ValueError('OCR vocabulary contains duplicate Unicode characters')
    full_manifest = json.loads(manifest.read_text(encoding='utf-8'))
    all_rows = full_manifest['rows'] if isinstance(full_manifest, dict) else full_manifest
    protocol = dict(version=2, manifest=str(manifest), manifest_sha256=manifest_digest,
                    rows=len(rows), manifest_rows=len(all_rows), smoke_rows=args.smoke_rows,
                    model=str(model), model_size=model_size,
                    provider='CPUExecutionProvider', onnxruntime=ort.__version__,
                    threads=args.threads, batch=args.batch, views=['gray', 'otsu'],
                    preprocess='autocontrast grayscale; invert view when border median<128; '
                               'Otsu from polarity-normalized gray; BGR; height48/width<=320; '
                               'bilinear; zero-pad to320; normalize[-1,1]',
                    decoding='compact CTC ids and frame max-scores when exported; otherwise stable softmax over recognition logits; greedy collapse; '
                             'confidence=mean emitted frame score; no top2/logits available',
                    stages=list(args.stages),
                    allow_cursive=args.allow_cursive,
                    normalization='none; literal Unicode only',
                    triage='confidence<0.5 or empty -> review; otherwise exact literal match -> agreement; '
                           'else disagreement. Confidence is uncalibrated; no action is automated.')
    args.out.mkdir(parents=True, exist_ok=True)
    protocol_path, journal = args.out / 'protocol.json', args.out / 'predictions.csv'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding='utf-8')) != protocol:
            raise ValueError('Output belongs to a different manifest, model or OCR protocol')
    elif journal.exists():
        raise FileExistsError('Existing predictions.csv has no bound protocol.json')
    else:
        save_json(protocol_path, protocol)
    fields = ['img_id', 'stage', 'view', 'image_path', 'category', 'calligrapher', 'script',
              'csv_character', 'literal_ocr', 'confidence', 'classification', 'low_confidence',
              'manifest_sha256']
    expected = {}
    for row in rows:
        for stage, field in (('target', 'target_path'), ('raw', 'raw_path'),
                             ('selected_source', 'selected_source')):
            if stage not in args.stages:
                continue
            if not row[field]:
                continue
            for view in ('gray', 'otsu'):
                expected[(str(row['img_id']), stage, view)] = (
                    str(Path(row[field]).resolve()), row['category'], row['calligrapher'],
                    row['script'], row['character'])
    completed = set()
    if journal.exists():
        with journal.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != fields:
                raise ValueError('Existing journal schema differs from protocol')
            for record in reader:
                if record['manifest_sha256'] != manifest_digest:
                    raise ValueError('Existing result row belongs to another manifest')
                key = (record['img_id'], record['stage'], record['view'])
                if key in completed:
                    raise ValueError(f'Duplicate result row: {key}')
                if (record['image_path'], record['category'], record['calligrapher'],
                        record['script'], record['csv_character']) != expected[key]:
                    raise ValueError(f'Resume journal identity differs: {key}')
                completed.add(key)
    tasks = [(row, stage, view, row[field])
             for row in rows for stage, field in
             (('target', 'target_path'), ('raw', 'raw_path'), ('selected_source', 'selected_source'))
             if stage in args.stages and row[field] for view in ('gray', 'otsu')
             if (str(row['img_id']), stage, view) not in completed]
    started = time.monotonic()
    done = len(completed)
    total_tasks = done + len(tasks)
    with journal.open('a', encoding='utf-8-sig' if not journal.exists() else 'utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not completed:
            writer.writeheader()
        for start in range(0, len(tasks), args.batch):
            batch = tasks[start:start + args.batch]
            cache = {}
            tensors = []
            for row, stage, view, image_path in batch:
                key = (image_path, stage)
                if key not in cache:
                    cache[key] = stage_views(image_path)
                tensors.append(cache[key][view])
            outputs_value = session.run(None, {inputs[0].name: np.stack(tensors)})
            if logits_ctc:
                logits = outputs_value[0]
                shifted = logits - logits.max(axis=-1, keepdims=True)
                exponent = np.exp(shifted)
                probabilities = exponent / exponent.sum(axis=-1, keepdims=True)
                indices, scores = probabilities.argmax(-1), probabilities.max(-1)
            else:
                indices, scores = outputs_value
            if indices.ndim != 2 or scores.shape != indices.shape or len(indices) != len(batch):
                raise ValueError(f'Unexpected compact CTC output shapes: {indices.shape}, {scores.shape}')
            for (row, stage, view, image_path), ids, probs in zip(batch, indices, scores):
                prediction, confidence = decode(ids, probs, characters)
                if not math.isfinite(confidence):
                    raise ValueError(f'Nonfinite OCR confidence for {row["img_id"]}/{stage}/{view}')
                low = confidence < .5
                classification = 'review' if low or not prediction else (
                    'agreement' if prediction == row['character'] else 'disagreement')
                writer.writerow(dict(img_id=row['img_id'], stage=stage, view=view,
                                     image_path=str(Path(image_path).resolve()), category=row['category'],
                                     calligrapher=row['calligrapher'], script=row['script'],
                                     csv_character=row['character'], literal_ocr=prediction,
                                     confidence=f'{confidence:.8f}', classification=classification,
                                     low_confidence=str(low).lower(), manifest_sha256=manifest_digest))
            stream.flush()
            done += len(batch)
            elapsed = time.monotonic() - started
            rate = (done - len(completed)) / elapsed
            save_json(args.out / 'status.json', dict(state='running', protocol_sha256=manifest_digest,
                          processed=done, total=total_tasks, tasks_per_second=rate,
                          eta_seconds=(len(tasks) - (done - len(completed))) / rate,
                          updated_at=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    with journal.open(encoding='utf-8-sig', newline='') as stream:
        results = list(csv.DictReader(stream))
    counts = {}
    for row in results:
        key = f'{row["stage"]}/{row["view"]}/{row["category"]}'
        counts.setdefault(key, dict(agreement=0, disagreement=0, review=0, low_confidence=0, rows=0))
        counts[key][row['classification']] += 1
        counts[key]['low_confidence'] += row['low_confidence'] == 'true'
        counts[key]['rows'] += 1
    elapsed = time.monotonic() - started
    new_results = len(tasks)
    summary = dict(state='complete', protocol=protocol, total_results=len(results), counts=counts,
                   run_seconds=elapsed, new_views_processed=new_results,
                   views_per_second=new_results / elapsed if elapsed else 0.0,
                   unique_images_per_second=new_results / elapsed / 2 if elapsed else 0.0,
                   interpretation='Triage only; literal Unicode OCR does not establish semantic identity. '
                                  'No normalization, relabeling, filtering or deletion.',
                   updated_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    save_json(args.out / 'summary.json', summary)
    save_json(args.out / 'status.json', dict(state='complete', protocol_sha256=manifest_digest,
              processed=len(results), total=len(results), updated_at=summary['updated_at']))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
