"""One single-threaded inference process per physical CPU core."""
import os
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np
import torch
from PIL import Image


def initialize(checkpoint, folder):
    global model, config, diffusion, vae, destination
    cores = list(range(10)) + list(range(14, 20))
    identity = multiprocessing.current_process()._identity[0]
    os.sched_setaffinity(0, {cores[(identity-1) % len(cores)]})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from src.unet.io import load
    from diffusers import AutoencoderKL
    model, config, state = load(checkpoint, 'cpu', use_ema=True)
    from src.eval.sampler import build_diffusion
    diffusion = build_diffusion(50, 'flow', {'sampler': 'heun', 'shift': 1.0})
    vae = AutoencoderKL.from_pretrained(config.vae_path, local_files_only=True).eval()
    destination = Path(folder)


def infer(job):
    from src.eval.sampler import sample_latents
    index, noise, conditions, glyph, hierarchy = job
    started = time.monotonic()
    if (destination / f'{index:04d}.png').exists() and (destination / f'{index:04d}.npy').exists():
        return index, np.load(destination / f'{index:04d}.npy'), 0.
    with torch.inference_mode():
        latent = sample_latents(model, diffusion, noise, conditions, 1., 1, 'cpu',
                                skel=glyph, hier_conds=hierarchy)
        image = vae.decode(latent / config.vae_scaling_factor + config.vae_shift_factor).sample
    array = ((image[0].permute(1, 2, 0).clamp(-1, 1)+1)*127.5).byte().numpy()
    Image.fromarray(array).save(destination / f'{index:04d}.png')
    np.save(destination / f'{index:04d}.npy', latent.numpy())
    return index, latent.numpy(), time.monotonic()-started


def install(checkpoint, output):
    import src.eval.in_mem_eval as evaluation
    folder = Path(output) / 'incremental'
    folder.mkdir(exist_ok=True)

    def sample(model, diffusion, cache, cfg_scale, dit_batch, device, use_self_cond, blend_alpha):
        if use_self_cond or cfg_scale != 1.:
            raise ValueError('Parallel S4 evaluator requires CFG=1 and no self conditioning')
        jobs = [(index, cache['noise'][index:index+1], cache['conds'][index:index+1],
                 cache['skels_latent'][index:index+1],
                 tuple(part[index:index+1] for part in cache['hier_conds']))
                for index in range(len(cache['noise']))]
        results = []
        started = time.monotonic()
        with ProcessPoolExecutor(max_workers=16, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=initialize, initargs=(str(checkpoint), str(folder))) as pool:
            for index, latent, seconds in pool.map(infer, jobs):
                results.append(latent)
                print(f'[cpu-parallel] saved {index+1}/{len(jobs)}; image={seconds:.2f}s; elapsed={time.monotonic()-started:.1f}s', flush=True)
        return torch.from_numpy(np.concatenate(results))

    evaluation._sample_set_latents = sample
