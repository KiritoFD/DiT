"""Bounded RAM prefetch and asynchronous PNG output; journal commits stay ordered."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps


def load_batch(rows):
    images = []
    for row in rows:
        with Image.open(row['image_path']) as image:
            images.append(ImageOps.pad(image.convert('RGB'), (512, 512),
                                      method=Image.Resampling.LANCZOS, color='white'))
    return rows, images


class PrefetchBatches:
    def __init__(self, rows, batch, depth=8):
        self.rows, self.batch, self.depth, self.position = rows, batch, depth, 0
        self.pool = ThreadPoolExecutor(max_workers=min(depth, 8), thread_name_prefix='input')
        self.pending = deque()
        self.fill()

    def fill(self):
        while len(self.pending) < self.depth and self.position < len(self.rows):
            batch = self.rows[self.position:self.position+self.batch]
            self.position += len(batch)
            self.pending.append(self.pool.submit(load_batch, batch))

    def __iter__(self):
        return self

    def __next__(self):
        if not self.pending:
            raise StopIteration
        result = self.pending.popleft().result()
        self.fill()
        return result

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def write_batch(root, rows, outputs, seeds):
    records = []
    for row, image, seed in zip(rows, outputs, seeds):
        native = root/'output/native512'/row['relative_path']
        train = root/'output/train256'/row['relative_path']
        native.parent.mkdir(parents=True, exist_ok=True)
        train.parent.mkdir(parents=True, exist_ok=True)
        image.save(native, compress_level=1)
        image.resize((256, 256), Image.Resampling.LANCZOS).save(train, compress_level=1)
        records.append(dict(img_id=row['img_id'], input=row['image_path'],
            input_pixel_sha256=row['pixel_sha256'], output_512=str(native), output_256=str(train),
            seed=seed, calligrapher=row['calligrapher'], script=row['script'], character=row['character']))
    return records


class AsyncWriter:
    def __init__(self, root, workers=4, depth=4):
        self.root, self.depth = root, depth
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='output')
        self.pending = deque()

    def submit(self, rows, outputs, seeds):
        self.pending.append(self.pool.submit(write_batch, self.root, rows, outputs, seeds))

    def collect(self, drain=False):
        result = []
        while self.pending and (drain or self.pending[0].done() or len(self.pending) >= self.depth):
            result.extend(self.pending.popleft().result())
        return result

    def close(self):
        self.pool.shutdown(wait=True)
