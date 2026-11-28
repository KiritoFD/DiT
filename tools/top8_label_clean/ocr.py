"""Audit actual training pixels with Duguang peak-timestep OCR and CPU image checks."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset

ASSETS = Path('/root/Workspace/jdj/ocr_duguang/assets')
sys.path.insert(0, str(ASSETS))
from duguang_model import DuguangOCR
from audit import write_json


class Images(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        cv2.setNumThreads(1)
        row = self.rows[i]
        try:
            with Image.open(row['image_path']) as image:
                gray = image.convert('L')
                pixels = np.asarray(gray)
                small = np.asarray(gray.resize((32, 32), Image.Resampling.BICUBIC), dtype=np.float32)
            ink = (pixels < 128).astype('uint8')
            count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
            areas = stats[1:, cv2.CC_STAT_AREA]
            ink_pixels = int(ink.sum())
            tiny = int(areas[areas < 5].sum())
            red_fraction = 0.0
            if row['raw']:
                with Image.open(row['raw']['path']) as image:
                    raw = ImageOps.exif_transpose(image).convert('RGB')
                    raw.thumbnail((128, 128))
                    rgb = np.asarray(raw, dtype=np.int16)
                red = (rgb[:, :, 0] > rgb[:, :, 1] + 35) & (rgb[:, :, 0] > rgb[:, :, 2] + 35)
                red_fraction = float(red.mean())
            result = dict(img_id=row['train']['img_id'], ink_ratio=ink_pixels / ink.size,
                          components=count-1, tiny_ink_fraction=tiny/max(1,ink_pixels),
                          red_fraction=red_fraction,
                          pixel_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                          width=pixels.shape[1], height=pixels.shape[0], error='')
            return (small / 127.5 - 1)[None], result
        except Exception as exc:
            return None, dict(img_id=row['train']['img_id'], error=repr(exc))


def identity(items):
    return items


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=1024)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = [json.loads(line) for line in (args.output / 'metadata.jsonl').open(encoding='utf-8')]
    journal = args.output / 'clean_ocr.csv'
    done = set()
    if journal.exists():
        with journal.open(encoding='utf-8') as handle:
            done = {r['img_id'] for r in csv.DictReader(handle)}
    pending = [r for r in rows if r['train']['img_id'] not in done]
    vocab = ['<blank>'] + [c.strip() for c in (ASSETS / 'vocab.txt').read_text().splitlines()]
    model = DuguangOCR(vocab_size=len(vocab))
    model.load_state_dict(torch.load(ASSETS / 'duguang_ft_ext.pt', map_location='cpu', weights_only=False)['model'], strict=True)
    model.cuda().eval().requires_grad_(False)
    fields = ['img_id', 'prediction', 'confidence', 'margin', 'top5', 'ink_ratio', 'components',
              'tiny_ink_fraction', 'red_fraction', 'pixel_sha256', 'width', 'height', 'error']
    started = time.monotonic()
    processed = len(done)
    loader = DataLoader(Images(pending), batch_size=args.batch, num_workers=args.workers,
                        collate_fn=identity, prefetch_factor=2)
    with journal.open('a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not done:
            writer.writeheader()
        for items in loader:
            good = [(x, r) for x, r in items if not r['error']]
            if good:
                inputs = torch.from_numpy(np.stack([x for x, _ in good])).cuda()
                logits = model(inputs).float()
                peak = logits.amax(-1).argmax(-1)
                prob = logits[torch.arange(len(good), device='cuda'), peak].softmax(-1)
                values, indices = prob.topk(5, dim=-1)
                for (_, result), scores, ids in zip(good, values.cpu().tolist(), indices.cpu().tolist()):
                    preds = [vocab[i] for i in ids]
                    result.update(prediction=preds[0], confidence=scores[0], margin=scores[0]-scores[1],
                                  top5=json.dumps(preds, ensure_ascii=False))
            writer.writerows(r for _, r in items)
            handle.flush()
            processed += len(items)
            seconds = time.monotonic() - started
            speed = (processed-len(done))/seconds
            status = dict(state='running', processed=processed, total=len(rows),
                          images_per_second=speed, eta_seconds=(len(rows)-processed)/speed,
                          seconds=seconds, batch=args.batch)
            write_json(args.output / 'ocr_status.json', status)
            if processed % (args.batch*8) == 0:
                print(json.dumps(status), flush=True)
    status.update(state='complete')
    write_json(args.output / 'ocr_status.json', status)
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    main()
