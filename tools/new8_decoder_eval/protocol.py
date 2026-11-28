import copy
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from tools.style_matrix.runtime.common import sha, save

ROOT = Path('assets/new8_20261115')


def rows(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def pixels(row):
    value = np.asarray(Image.open(row['image_path']).convert('RGB'), dtype=np.uint8)
    assert value.shape == (256, 256, 3), row['image_path']
    return value


def pixel_sha(value):
    return hashlib.sha256(value[..., 0].tobytes()).hexdigest()


@torch.no_grad()
def prepare(out, vae):
    from src.utils.std_soft_glyph import StdSoftGlyphStore
    panel = rows(ROOT / 'eval/eval_test200.csv')
    train = rows(ROOT / 'train.csv')
    assert not ({r['img_id'] for r in panel} & {r['img_id'] for r in train})
    images = np.stack([pixels(r) for r in panel])
    train_hashes = {pixel_sha(pixels(r)) for r in train}
    overlap = np.array([pixel_sha(im) in train_hashes for im in images])
    store = StdSoftGlyphStore(str(ROOT / 'std_bbox64'), is_train=False, eval_sigma=.65, strict=True)
    glyph = torch.stack([store.get(int(r['script_id']), r['character'], sigma=.65) for r in panel])
    writer_map = json.loads((ROOT / 'callig_remap.json').read_text())
    script_map = json.loads((ROOT / 'font_remap.json').read_text())
    writers = torch.tensor([writer_map[r['calligrapher_id']] for r in panel])
    scripts = torch.tensor([script_map[r['script_id']] for r in panel])
    noise = torch.randn(len(panel), 4, 32, 32, generator=torch.Generator().manual_seed(0))
    gt = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 127.5 - 1
    latents = []
    for start in range(0, len(panel), 8):
        latents.append((vae.encode(gt[start:start + 8].cuda()).latent_dist.mode() * .18215).cpu())
    fm_t = torch.randn(len(panel), generator=torch.Generator().manual_seed(20261116)).sigmoid()
    fm_noise = torch.randn(len(panel), 4, 32, 32, generator=torch.Generator().manual_seed(20261117))
    cache = dict(rows=panel, images_u8=images, gt=gt, glyph=glyph, writers=writers, scripts=scripts,
                 noise=noise, gt_latents=torch.cat(latents), fm_t=fm_t, fm_noise=fm_noise, train_overlap=overlap)
    torch.save(cache, out / 'panel.pt')
    s10_overlap = None
    meta_path = Path('/dev/shm/s10_cali_bw_data/meta.npz')
    if meta_path.exists():
        meta = np.load(meta_path, allow_pickle=False)
        lookup = {int(i): int(s) for i, s in zip(meta['img_id'], meta['split'])}
        counts = [lookup.get(int(r['img_id']), -1) for r in panel]
        s10_overlap = {str(k): counts.count(k) for k in (-1, 0, 1, 2)}
    save(out / 'protocol.json', dict(panel=str(ROOT / 'eval/eval_test200.csv'), n=len(panel),
        csv_sha256=sha(ROOT / 'eval/eval_test200.csv'), train_csv_sha256=sha(ROOT / 'train.csv'),
        train_id_overlap=0, train_pixel_overlap=int(overlap.sum()), s10_split_counts=s10_overlap,
        s10_split_codes={'-1': 'not in decoder corpus', '0': 'decoder train', '1': 'decoder val', '2': 'decoder test'},
        seed=0, noise_device='CPU fixed full-panel tensor', noise_sha256=hashlib.sha256(noise.numpy().tobytes()).hexdigest(),
        glyph_sha256=hashlib.sha256(glyph.numpy().tobytes()).hexdigest(), sampler='Heun', steps=50, nfe=100,
        shift=1, cfg=1, std_sigma=.65, scaling=.18215, shift_factor=0.,
        gt_fm_latent='frozen original SD encoder posterior MODE *0.18215',
        comparison='same generated latent decoded twice, each with its matching post_quant_conv'))
    return cache


def load_decoders(s10_path):
    from diffusers import AutoencoderKL
    from tools.vae.s10_cali_bw.prune import StudentDecoder, S10_WIDTHS, build_decoder
    base = AutoencoderKL.from_pretrained('pretrained_models/sd-vae-ft-ema', torch_dtype=torch.float32,
                                          local_files_only=True).eval().requires_grad_(False)
    p0 = torch.load('experiments/s10_cali_bw/checkpoints/p0_pruned_init.pt', map_location='cpu', weights_only=False)
    h = hashlib.sha256()
    for name, value in sorted(base.state_dict().items()):
        h.update(name.encode()); h.update(value.numpy().tobytes())
    assert h.hexdigest() == p0['vae_sha256'], 'S10 encoder/base VAE provenance mismatch'
    student = StudentDecoder(copy.deepcopy(base.post_quant_conv), build_decoder(S10_WIDTHS, out_channels=1))
    state = torch.load(s10_path, map_location='cpu', weights_only=False)
    weights = state['ema'] if 'ema' in state else state['ema_state_dict']
    student.load_state_dict(weights, strict=True)
    info = dict(path=str(s10_path), sha256=sha(s10_path), stage=state['stage'], stage_update=state['update'],
                base_vae_state_sha256=h.hexdigest(), output='1ch gray repeated to RGB', original_source_verified=True)
    return base.cuda(), student.cuda().eval().requires_grad_(False), info
