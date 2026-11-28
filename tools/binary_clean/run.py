"""CPU batch CLI. Dependencies: numpy, opencv-python, pillow."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

from algorithm import clean


def process(job):
    source, destination, size = job
    cv2.setNumThreads(1)
    began = time.perf_counter()
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image).convert('RGBA')
        background = Image.new('RGBA', image.size, 'white')
        background.alpha_composite(image)
        rgb = np.asarray(background.convert('RGB'))
    binary, _, _, metadata = clean(rgb, size)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(binary).save(destination)
    return dict(source=str(source), output=str(destination),
                seconds=time.perf_counter()-began, **metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--size', type=int, default=512)
    args = parser.parse_args()
    if args.input.is_file():
        jobs = [(args.input, args.output, args.size)]
        report = args.output.with_suffix('.csv')
    elif args.input.is_dir():
        source_root = args.input.resolve()
        output_root = args.output.resolve()
        if output_root == source_root or source_root in output_root.parents:
            parser.error('Output must be outside the input directory.')
        paths = sorted(p for p in source_root.rglob('*')
                       if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'})
        # Retain the source extension in the stem to prevent foo.jpg/foo.png collisions.
        jobs = [(p, output_root / p.relative_to(source_root).parent / (p.name+'.png'), args.size)
                for p in paths]
        report = output_root / 'results.csv'
    else:
        parser.error('Input does not exist.')
    if not jobs:
        parser.error('No supported images found.')
    if any(source.resolve() == destination.resolve() for source, destination, _ in jobs):
        parser.error('Source and destination must differ.')
    report.parent.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool, report.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = None
        for index, row in enumerate(pool.map(process, jobs, chunksize=16), 1):
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            if index % 1000 == 0:
                handle.flush()
                print(f'{index}/{len(jobs)}; {index/(time.perf_counter()-began):.1f} images/s', flush=True)
    print(f'{len(jobs)} images; {time.perf_counter()-began:.3f}s including I/O; report={report}')


if __name__ == '__main__':
    main()
