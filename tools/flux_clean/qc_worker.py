"""CPU-only OCR gate for the append-only generated-image index."""
import csv
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import onnxruntime as ort
from opencc import OpenCC

ROOT = Path('/root/Workspace/jdj/flux_clean/output')
ASSETS = Path('/root/Workspace/jdj/ocr_duguang/assets')


def save(value):
    temp = ROOT / 'qc_status.tmp'
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(ROOT / 'qc_status.json')


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    normalize = OpenCC('t2s').convert
    vocab = [v.strip() for v in (ASSETS / 'vocab.txt').read_text(encoding='utf-8').splitlines()]
    chars = ['<blank>'] + vocab
    spec = importlib.util.spec_from_file_location('duguang', ASSETS / 'duguang_model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.DuguangOCR(len(chars)).eval()
    model.load_state_dict(torch.load(ASSETS / 'duguang_ft_ext.pt', map_location='cpu', weights_only=False)['model'], strict=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession('/root/Workspace/jdj/ocr_secondary/assets/ch_PP-OCRv5_rec_server.onnx',
                                 sess_options=options, providers=['CPUExecutionProvider'])
    ppchars = ['<blank>'] + session.get_modelmeta().custom_metadata_map['character'].splitlines() + [' ']
    done = set()
    counts = {'accepted': 0, 'rejected_character': 0, 'review': 0}
    journal = ROOT / 'qc_predictions.csv'
    if journal.exists():
        with journal.open(encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                done.add(r['path'])
                counts[r['qc']] += 1
    handles, writers = {}, {}

    def emit(rows):
        if not rows:
            return
        tensors, pp = [], []
        for r in rows:
            with Image.open(r['path']) as image:
                gray = np.asarray(image.convert('L').resize((32, 32), Image.Resampling.BICUBIC), dtype=np.float32)
                tensors.append(torch.from_numpy(gray / 127.5 - 1)[None])
                rgb = np.asarray(image.convert('RGB').resize((48, 48), Image.Resampling.BILINEAR), dtype=np.float32)
                x = np.zeros((3, 48, 320), dtype=np.float32)
                x[:, :, :48] = rgb[:, :, ::-1].transpose(2, 0, 1) / 127.5 - 1
                pp.append(x)
        logits = model(torch.stack(tensors))
        peak = logits.amax(-1).argmax(-1)
        prob = logits[torch.arange(len(rows)), peak].softmax(-1)
        primary_conf, primary_idx = prob.max(-1)
        output = session.run(None, {session.get_inputs()[0].name: np.stack(pp)})[0]
        ids, probs = output.argmax(-1), output.max(-1)
        for i, r in enumerate(rows):
            text, scores, previous = [], [], -1
            for index, score in zip(ids[i], probs[i]):
                if index and index != previous:
                    text.append(ppchars[index])
                    scores.append(float(score))
                previous = index
            secondary = ''.join(text)
            secondary_conf = float(np.mean(scores)) if scores else 0.
            primary = chars[int(primary_idx[i])]
            confidence = float(primary_conf[i])
            labels = {normalize(v) for v in json.loads(r['char'])}
            one, two = normalize(primary), normalize(secondary)
            if one in labels and two in labels and confidence >= .8 and secondary_conf >= .8:
                qc = 'accepted'
            elif len(secondary) == 1 and one == two and one not in labels and confidence >= .9 and secondary_conf >= .9:
                qc = 'rejected_character'
            else:
                qc = 'review'
            result = dict(r, primary_prediction=primary, primary_confidence=confidence,
                          secondary_prediction=secondary, secondary_confidence=secondary_conf, qc=qc)
            for name in ['qc_predictions', 'cleaned' if qc == 'accepted' else qc]:
                if name not in handles:
                    path = ROOT / (name + '.csv')
                    new = not path.exists()
                    handles[name] = path.open('a', encoding='utf-8-sig', newline='')
                    writers[name] = csv.DictWriter(handles[name], fieldnames=list(result))
                    if new:
                        writers[name].writeheader()
                writers[name].writerow(result)
                handles[name].flush()
            done.add(r['path'])
            counts[qc] += 1
        save(dict(state='running', checked=len(done), counts=counts, device='CPU',
                  rule='both OCR models match an original alias after t2s, confidence>=0.8; not a style-quality guarantee'))

    source_path = ROOT / 'images.csv'
    while not source_path.exists():
        save(dict(state='waiting_for_generation', checked=len(done), counts=counts, device='CPU'))
        time.sleep(3)
    with source_path.open(encoding='utf-8-sig', newline='') as source:
        line = source.readline()
        while not line.endswith('\n'):
            source.seek(0)
            time.sleep(1)
            line = source.readline()
        header = next(csv.reader([line]))
        while True:
            batch = []
            while len(batch) < 8:
                pos = source.tell()
                line = source.readline()
                if not line or not line.endswith('\n'):
                    source.seek(pos)
                    break
                row = dict(zip(header, next(csv.reader([line]))))
                if row['path'] not in done:
                    batch.append(row)
            emit(batch)
            if not batch:
                status = json.loads((ROOT / 'status.json').read_text())
                if status['state'] == 'complete':
                    assert len(done) == status['completed']
                    save(dict(state='complete', checked=len(done), counts=counts, device='CPU'))
                    break
                if status['state'] == 'failed':
                    save(dict(state='generation_failed', checked=len(done), counts=counts, device='CPU'))
                    break
                time.sleep(3)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        save(dict(state='failed', error=repr(exc)))
        raise
