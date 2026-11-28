"""Calibrate actual paired-image batches, then resume a separate full redraw dataset."""
import argparse
from collections import defaultdict
import csv
import gc
import hashlib
import json
from pathlib import Path
import random
import time

from PIL import Image, ImageOps
import torch
from paired_pipeline import PairedKleinPipeline

ROOT = Path('/root/Workspace/jdj/flux_clean/output')
SOURCE = Path('/root/Workspace/jdj/top8_images_20261127/images.csv')
MODEL = Path('/root/Workspace/models/FLUX.2-klein-4B')
PROMPT = ('请参考输入图像，创作一幅图像质量更好的中国传统毛笔书法作品。\n'
          '图像中的汉字是「{char}」，书体为「{script}」。以原图为字形和书写风格依据，保持汉字正确、偏旁结构和必要的笔画连接关系，'
          '保留原作品的结体特点、运笔习惯和书法韵味。在此基础上进行图像质量优化，锐化和噪点去除：'
          '允许笔画细节如飞白噪点与原图有所不同但不要改变字的结构，结果应当比原图更自然、更协调、更有表现力，减少破碎。'
          '画面只包含一个完整汉字，黑色墨迹、纯白背景，构图居中，留白自然，保留真实毛笔书写的质感。')
SCRIPTS = {'楷': '楷书', '草': '草书', '行': '行书', '隶': '隶书', '篆': '篆书'}


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def image(row):
    with Image.open(row['path']) as im:
        return ImageOps.pad(im.convert('RGB'), (512, 512), method=Image.Resampling.LANCZOS, color='white')


def prompt(row):
    chars, scripts = json.loads(row['char']), json.loads(row['script'])
    assert chars and len(chars[0]) == 1, (row['path'], chars)
    script = '、'.join(SCRIPTS.get(s, s) for s in scripts)
    return PROMPT.format(char=chars[0], script=script)


def seed(row):
    return int(hashlib.sha256(row['relative_path'].encode()).hexdigest()[:8], 16)


def generate(pipe, batch):
    cached = getattr(pipe, '_uniform_prompt_embeds', None)
    conditioning = dict(prompt_embeds=cached.repeat(len(batch), 1, 1)) if cached is not None else dict(prompt=[prompt(r) for r in batch])
    return pipe(image=[image(r) for r in batch], **conditioning,
                height=512, width=512, num_inference_steps=4, guidance_scale=1.0,
                max_sequence_length=512,
                generator=[torch.Generator(device='cuda').manual_seed(seed(r)) for r in batch]).images


@torch.inference_mode()
def main(args):
    ROOT.mkdir(parents=True, exist_ok=True)
    with SOURCE.open(encoding='utf-8-sig', newline='') as f:
        allrows = list(csv.DictReader(f))
    eligible, excluded = [], []
    for row in allrows:
        chars, scripts = json.loads(row['char']), json.loads(row['script'])
        if chars and len(chars[0]) == 1 and scripts and all(s in SCRIPTS for s in scripts):
            eligible.append(row)
        else:
            excluded.append(dict(path=row['path'], labels=chars, scripts=scripts))
    save(ROOT / 'excluded.json', excluded)
    save(ROOT / 'status.json', dict(state='loading', mode=args.mode, eligible=len(eligible), excluded=len(excluded)))
    options = dict(text_encoder=None, tokenizer=None) if args.uniform_cached else {}
    pipe = PairedKleinPipeline.from_pretrained(str(MODEL), torch_dtype=torch.bfloat16, local_files_only=True, **options).to('cuda')
    cached_prompt = None
    if args.uniform_cached:
        cache = torch.load(ROOT / 'uniform_prompt_experiment/uniform_prompt_embeds.pt', map_location='cpu', weights_only=True)
        pipe._uniform_prompt_embeds = cache['prompt_embeds'].cuda()
        cached_prompt = cache['prompt']
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing()
    import diffusers, transformers
    save(ROOT / 'protocol.json', dict(model=str(MODEL), torch=torch.__version__, diffusers=diffusers.__version__,
         transformers=transformers.__version__, dtype='bfloat16', steps=4, guidance=1., resolution=[512, 512],
         prompt_template=PROMPT, source_csv=str(SOURCE), reference='strict 1-to-1 image/prompt pairing',
         labels='first original alias; all original aliases retained in output CSV', excluded=len(excluded),
         uniform_cached=args.uniform_cached, active_prompt=cached_prompt, text_encoder_loaded=pipe.text_encoder is not None))
    if args.mode == 'benchmark':
        rng = random.Random(20261127)
        groups = defaultdict(list)
        for r in eligible:
            groups[r['author']].append(r)
        selected = []
        for group in groups.values():
            selected.extend(rng.sample(group, 4))
        # Include the user's example when it is present in the dataset.
        example = next((r for r in eligible if '奉' in json.loads(r['char']) and '楷' in json.loads(r['script'])), None)
        if example:
            selected[0] = example
        generate(pipe, selected[:1])  # warm up once
        metrics = []
        for size in [1, 2, 4, 8, 16, 32]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            began = time.monotonic()
            try:
                result = generate(pipe, selected[:size])
                torch.cuda.synchronize()
                seconds = time.monotonic() - began
                record = dict(batch=size, seconds=seconds, images_per_second=size / seconds,
                              peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                              peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
                if size <= 8:
                    folder = ROOT / 'benchmark' / ('batch%d' % size)
                    folder.mkdir(parents=True, exist_ok=True)
                    for i, (r, im) in enumerate(zip(selected, result)):
                        im.save(folder / ('%02d.png' % i))
                del result
                metrics.append(record)
                save(ROOT / 'batch_metrics.json', metrics)
                print('BATCH', json.dumps(record), flush=True)
            except torch.OutOfMemoryError:
                metrics.append(dict(batch=size, error='CUDA out of memory'))
                gc.collect()
                torch.cuda.empty_cache()
                break
        good = [m for m in metrics if 'error' not in m and m['peak_reserved_gib'] < 23]
        best = max(good, key=lambda x: x['images_per_second'])
        save(ROOT / 'batch_metrics.json', metrics)
        save(ROOT / 'config.json', dict(batch=best['batch'], benchmark=best))
        # A distinct, author-balanced preview uses the selected production batch.
        folder = ROOT / 'preview'
        folder.mkdir(exist_ok=True)
        manifest = []
        for first in range(0, len(selected), best['batch']):
            batch = selected[first:first + best['batch']]
            for r, im in zip(batch, generate(pipe, batch)):
                index = len(manifest)
                im.save(folder / ('%02d.png' % index))
                image(r).save(folder / ('%02d_source.png' % index))
                manifest.append(dict(r, generated=str(folder / ('%02d.png' % index))))
        save(ROOT / 'preview.json', manifest)
        save(ROOT / 'status.json', dict(state='benchmark_complete', batch=best['batch'], preview=len(manifest),
             eligible=len(eligible), excluded=len(excluded), full_estimated_hours=len(eligible) / best['images_per_second'] / 3600))
        return
    size = json.loads((ROOT / 'config.json').read_text())['batch']
    fields = ['author', 'char', 'script', 'works', 'path', 'source_path', 'relative_path', 'seed']
    journal = ROOT / 'images.csv'
    done = set()
    if journal.exists():
        with journal.open('rb+') as f:
            f.seek(0, 2)
            length = f.tell()
            f.seek(max(0, length - 65536))
            tail = f.read()
            if tail and not tail.endswith(b'\n'):
                end = tail.rfind(b'\n')
                if end < 0:
                    raise RuntimeError('Incomplete CSV tail')
                f.truncate(max(0, length - 65536) + end + 1)
        with journal.open(encoding='utf-8-sig', newline='') as f:
            done = {r['source_path'] for r in csv.DictReader(f)}
    new = not journal.exists()
    started = time.monotonic()
    completed = len(done)
    pending = [r for r in eligible if r['path'] not in done]
    if args.uniform_cached:
        save(ROOT / 'prompt_transition.json', dict(completed_before_uniform=completed, uniform_prompt=cached_prompt,
             seed_rule='unchanged SHA256(relative_path)', note='Existing outputs retained; remaining images use cached uniform prompt'))
    with journal.open('a', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
            f.flush()
        for first in range(0, len(pending), size):
            batch = pending[first:first + size]
            outputs = generate(pipe, batch)
            for r, output in zip(batch, outputs):
                dest = ROOT / r['relative_path']
                dest.parent.mkdir(parents=True, exist_ok=True)
                temp = dest.with_suffix('.tmp.png')
                output.save(temp)
                temp.replace(dest)
                writer.writerow(dict(author=r['author'], char=r['char'], script=r['script'], works=r['works'],
                     path=str(dest), source_path=r['path'], relative_path=r['relative_path'], seed=seed(r)))
                completed += 1
            f.flush()
            save(ROOT / 'status.json', dict(state='running', completed=completed, total=len(eligible),
                 batch=size, elapsed_seconds=time.monotonic() - started, excluded=len(excluded),
                 uniform_cached=args.uniform_cached, images_per_second=(completed-len(done))/(time.monotonic()-started)))
            print('COMPLETED', completed, flush=True)
    save(ROOT / 'status.json', dict(state='complete', completed=completed, total=len(eligible), excluded=len(excluded)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['benchmark', 'full'], required=True)
    parser.add_argument('--uniform-cached', action='store_true')
    args = parser.parse_args()
    try:
        main(args)
    except Exception as exc:
        ROOT.mkdir(parents=True, exist_ok=True)
        save(ROOT / 'status.json', dict(state='failed', error=repr(exc)))
        raise
