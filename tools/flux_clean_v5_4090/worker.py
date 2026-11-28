"""Cached-prompt Klein cleaning; one reference per item, independent reproducible outputs."""
import argparse
import csv
import gc
import hashlib
import json
import signal
import time
from collections import defaultdict, deque
from pathlib import Path

import torch
from PIL import Image, ImageOps
from diffusers import Flux2KleinPipeline
from performance.io_pipeline import PrefetchBatches, AsyncWriter


class PairedKleinPipeline(Flux2KleinPipeline):
    @torch.no_grad()
    def prepare_image_latents(self, images, batch_size, generator, device, dtype):
        assert len(images) == batch_size, (len(images), batch_size)
        image = torch.cat(images, dim=0).to(device=next(self.vae.parameters()).device, dtype=dtype)
        latent = self._encode_vae_image(image, generator=None)
        ids = self._prepare_image_ids([latent[:1]]).repeat(batch_size, 1, 1).to(device)
        packed = self._pack_latents(latent).to(device)
        assert packed.shape[0] == batch_size and ids.shape[:2] == packed.shape[:2]
        return packed, ids


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def seed(row):
    return int(hashlib.sha256(row['relative_path'].encode()).hexdigest()[:8], 16)


def create_pipe(root, slicing=True, compile_mode='none'):
    torch.set_num_threads(8)
    pipe = PairedKleinPipeline.from_pretrained(root.parent/'models/FLUX.2-klein-4B',
        text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16, local_files_only=True).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing() if slicing else pipe.vae.disable_slicing()
    if compile_mode == 'regional':
        compile_transformer(pipe)
    elif compile_mode != 'none':
        raise ValueError(compile_mode)
    return pipe


def compile_transformer(pipe):
    # Torch 2.5 guards processor identity; share only proven stateless processors
    # so repeated layers reuse graphs instead of exhausting the 8-graph limit.
    shared, processors = {}, {}
    for name, processor in pipe.transformer.attn_processors.items():
        assert not vars(processor), 'Stateful attention processors cannot be shared'
        processors[name] = shared.setdefault(type(processor),processor)
    pipe.transformer.set_attn_processor(processors)
    pipe.transformer.compile_repeated_blocks(fullgraph=True,dynamic=False,mode='default')


def preview(root, rows):
    cell, gap, label = 160, 10, 70
    groups = defaultdict(list)
    for row in rows:
        groups[row['calligrapher']].append(row)
    chosen = [r for values in groups.values() for r in values[:2]]
    if len(chosen) < 16:
        return
    image = Image.new('RGB', (label+2*cell+3*gap, 40+len(chosen)*(cell+gap)), '#eeeeee')
    from PIL import ImageDraw
    draw = ImageDraw.Draw(image)
    draw.text((label+gap, 10), 'INPUT', fill='black')
    draw.text((label+2*gap+cell, 10), 'KLEIN', fill='black')
    for i, row in enumerate(chosen):
        y = 40+i*(cell+gap)
        draw.text((5,y+50), str(row['img_id']), fill='black')
        for j, path in enumerate((row['image_path'], str(root/'output/train256'/row['relative_path']))):
            with Image.open(path) as sample:
                image.paste(sample.convert('RGB').resize((cell,cell)), (label+gap+j*(cell+gap),y))
    image.save(root/'output/preview16.png')


@torch.inference_mode()
def main(args):
    root = args.root
    if args.config:
        config = json.loads(args.config.read_text())
        args.batch, args.vae_slicing, args.compile_mode = config['batch'], config['vae_slicing'], config['compile_mode']
    output = root/'output'
    output.mkdir(exist_ok=True)
    assert (root/'setup/transfer_verified.json').is_file()
    cache = torch.load(root/'input/conditioning/uniform_prompt_embeds.pt', map_location='cpu', weights_only=True)
    text = (root/'tools/prompt.txt').read_text(encoding='utf-8').strip()
    assert cache['prompt'].strip() == text and '{char}' not in text and '{script}' not in text
    rows = list(csv.DictReader((root/'input/train.csv').open(encoding='utf-8-sig')))
    journal = output/'completed.jsonl'
    done = {}
    if journal.exists():
        for line in journal.read_text().splitlines():
            r = json.loads(line)
            assert r['img_id'] not in done
            assert Path(r['output_256']).is_file() and Path(r['output_512']).is_file()
            done[r['img_id']] = r
    # The first 16 cover all writers; the remaining pass reuses the same journal.
    groups = defaultdict(list)
    for row in rows:
        groups[row['calligrapher']].append(row)
    first = [r for values in groups.values() for r in values[:2]]
    ids = {r['img_id'] for r in first}
    pending = [r for r in first+ [r for r in rows if r['img_id'] not in ids] if r['img_id'] not in done]
    model = root.parent/'models/FLUX.2-klein-4B'
    pipe = create_pipe(root, args.vae_slicing, args.compile_mode)
    embeds = cache['prompt_embeds'].to('cuda')
    del cache
    gc.collect()
    import diffusers, transformers
    save(output/'protocol.json', dict(model=str(model), torch=torch.__version__,
        diffusers=diffusers.__version__, transformers=transformers.__version__, prompt=text,
        cached_prompt=True, text_encoder_loaded=pipe.text_encoder is not None,
        prompt_has_character_or_script_labels=False, steps=4, guidance=1., resolution=512,
        train_resolution=256, batch=args.batch, seeds='SHA256(relative_path) first 32 bits',
        prefetch_batches=args.prefetch_batches, async_writers=4, png_compress_level=1,
        vae_slicing=args.vae_slicing, compile_mode=args.compile_mode,
        rows=len(rows), image_pairing='one independent reference per batch item',
        output_role='generated cleaning candidates; original data preserved'))
    timings, new_count = [], 0
    history = deque(maxlen=31)
    stop_requested = False
    def request_stop(*_):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    reader, writer = PrefetchBatches(pending,args.batch,args.prefetch_batches), AsyncWriter(root)
    last_inference, preview_written = 0., (output/'preview16.png').is_file()
    with journal.open('a', buffering=1) as log:
        def commit(records):
            nonlocal new_count, preview_written
            for record in records:
                assert record['img_id'] not in done
                log.write(json.dumps(record,ensure_ascii=False)+'\n')
                done[record['img_id']] = record
            new_count += len(records)
            if not preview_written and all(row['img_id'] in done for row in first):
                preview(root,first)
                preview_written = True
            now = time.time()
            history.append((len(done),now))
            rate = None
            if len(history)>1:
                rate=(history[-1][0]-history[0][0])/(history[-1][1]-history[0][1])
            status=dict(state='running',completed=len(done),total=len(rows),last_batch_seconds=last_inference,
                images_per_second=rate,remaining_hours=(len(rows)-len(done))/rate/3600 if rate else None,
                inference_images_per_second=1/(sum(timings[-20:])/len(timings[-20:])) if timings else None,
                peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                batch=args.batch,compile_mode=args.compile_mode,prefetch_batches=args.prefetch_batches,
                eta_basis='wall clock of saved and journaled images',updated=now)
            save(output/'status.json',status)
            print(json.dumps(status),flush=True)

        try:
          for batch,images in reader:
            if stop_requested:break
            commit(writer.collect())
            actual=len(batch)
            padded=batch+[batch[-1]]*(args.batch-actual)
            images=images+[images[-1]]*(args.batch-actual)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            began = time.monotonic()
            results = pipe(image=images, prompt_embeds=embeds.repeat(args.batch,1,1),
                height=512, width=512, num_inference_steps=4, guidance_scale=1., max_sequence_length=512,
                generator=[torch.Generator('cuda').manual_seed(seed(row)) for row in padded]).images
            torch.cuda.synchronize()
            seconds = time.monotonic()-began
            assert len(results)==args.batch
            last_inference=seconds
            timings.append(seconds/actual)
            writer.submit(batch,results[:actual],[seed(row) for row in batch])
        finally:
            commit(writer.collect(drain=True))
            reader.close()
            writer.close()
    if stop_requested:
        save(output/'STOPPED.json',dict(completed=len(done),updated=time.time()))
        return
    with (output/'train.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0])+['klein_source_path'])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row,klein_source_path=row['image_path'],image_path=done[row['img_id']]['output_256']))
    save(output/'DONE.json',dict(completed=len(done),total=len(rows)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/root/Workspace/DiT_clean_v5_20261128'))
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--prefetch-batches',type=int,default=8)
    parser.add_argument('--vae-slicing',action='store_true')
    parser.add_argument('--compile-mode',choices=('none','regional'),default='none')
    parser.add_argument('--config',type=Path)
    main(parser.parse_args())
