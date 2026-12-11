"""Evaluate rescued native S4 checkpoints on the frozen final panels; no training."""
import argparse
import csv
import hashlib
import io
import json
import time
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

import torch

from src.unet.io import build, checkpoint_config, evaluate
from src.utils.std_soft_glyph import StdSoftGlyphStore
from tools.posttrain_1203.evaluate import align_characters, save_json, validate_metrics


def metadata_digest(path):
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith('/data.pkl'))
        return hashlib.sha256(archive.read(name)).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--candidate')
    parser.add_argument('--panel')
    args = parser.parse_args()
    study = json.loads((args.root / 'spec.json').read_text(encoding='utf-8'))
    panels = json.loads(Path(study['panel_manifest']).read_text(encoding='utf-8'))
    candidates = study['candidates']
    if args.prepare:
        checks = []
        for candidate in candidates:
            path = Path(candidate['checkpoint'])
            assert path.stat().st_size == candidate['size'], path
            assert metadata_digest(path) == candidate['metadata_sha256'], path
            state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
            config = checkpoint_config(state)
            assert state['train_steps'] == candidate['step']
            assert config.style_matrix_repr == 2 and config.style_matrix_injection == 1
            assert config.num_writers == 8 and config.num_scripts == 3
            assert config.vae_scaling_factor == study['sf'] and config.vae_shift_factor == study['shift']
            assert list(state['ema']) == list(state['delta'])
            assert state['ema']['backbone.writer.weight'].shape[0] == 9
            assert state['ema']['backbone.script.weight'].shape[0] == 4
            checks.append({'candidate': candidate['name'], 'size': path.stat().st_size,
                           'metadata_sha256': candidate['metadata_sha256'], 'step': state['train_steps'],
                           'original_config': asdict(config), 'ema_tensors': len(state['ema'])})
            del state
        store = StdSoftGlyphStore(study['overrides']['std_soft_root'], is_train=False,
                                  eval_sigma=.65, preload=False, strict=True)
        for info in panels['panels'].values():
            path = Path(info['path'])
            assert hashlib.sha256(path.read_bytes()).hexdigest() == info['sha256']
            rows = list(csv.DictReader(path.open(encoding='utf-8-sig')))
            assert len(rows) == info['rows']
            assert all(Path(row['image_path']).is_file() for row in rows)
            store.assert_coverage(((int(row['script_id']), row['character']) for row in rows), label=path.name)
        for key in ('vae_path', 'std_soft_root', 'callig_remap_json', 'font_remap_json', 'data_csv'):
            assert Path(study['overrides'][key]).exists(), key
        assert json.loads(Path(study['overrides']['callig_remap_json']).read_text()) == {str(i): i for i in range(8)}
        assert json.loads(Path(study['overrides']['font_remap_json']).read_text()) == {'0': 0, '3': 1, '8': 2}
        save_json(args.root / 'cpu_identity_check.json', {'cuda_used': False, 'checks': checks,
                  'panels_verified': {k: v['rows'] for k, v in panels['panels'].items()},
                  'boundary': 'Only size and small data.pkl SHA, not a whole-checkpoint digest; no tensor/image/latent hashing.'})
        print('CPU_IDENTITY_COMPLETE', flush=True)
        return

    assert args.candidate is not None and args.panel is not None
    assert (args.root / 'cpu_identity_check.json').is_file()
    candidate = next(c for c in candidates if c['name'] == args.candidate)
    panel = panels['panels'][args.panel]
    path = Path(candidate['checkpoint'])
    assert path.stat().st_size == candidate['size']
    assert metadata_digest(path) == candidate['metadata_sha256']
    source = Path(panel['path'])
    content = source.read_bytes()
    assert hashlib.sha256(content).hexdigest() == panel['sha256']
    rows = list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))))
    assert len(rows) == panel['rows']
    assert '4090' in torch.cuda.get_device_name(0)
    identity = {'version': 1, 'checkpoint': str(path), 'checkpoint_sha256': candidate['sha256'],
                'checkpoint_metadata_sha256': candidate['metadata_sha256'], 'checkpoint_size': candidate['size'],
                'step': candidate['step'], 'source_csv': str(source), 'source_csv_sha256': panel['sha256'],
                'n': len(rows), 'device': torch.cuda.get_device_name(0), 'ema': True,
                'sampler': 'heun', 'steps': 50, 'cfg': 1., 'eval_batch': 16,
                'noise': 'unchanged official fixed_eval_noise from source row order',
                'set_name': args.panel, 'evaluation_overrides': study['overrides'],
                'identity_boundary': 'Null SHA means native archive has no published full-file SHA; small metadata digest and size are checked.'}
    output = args.root / 'results' / args.candidate / args.panel
    done = output / 'complete.json'
    if done.is_file():
        report = json.loads(done.read_text(encoding='utf-8'))
        assert report['identity'] == identity
        assert report['metrics'] == validate_metrics(output, rows, candidate['step'], args.panel)
        print('ALREADY_COMPLETE', args.candidate, args.panel, flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    request = output / 'request.json'
    if request.is_file():
        assert json.loads(request.read_text(encoding='utf-8')) == identity
    else:
        assert not (output / 'eval_stdskel_batch.csv').exists()
        save_json(request, identity)
    started = time.perf_counter()
    torch.set_num_threads(8)
    state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    config = checkpoint_config(state)
    aligned, remap = align_characters(study['overrides']['data_csv'], rows, output)
    config = replace(config, **study['overrides'], eval_csv=str(aligned), char_remap_json=str(remap),
                     eval_batch=16, eval_steps=50, output=str(output))
    model = build(config).cuda().to(memory_format=torch.channels_last)
    model.load_state_dict({k.removeprefix('_orig_mod.'): v for k, v in state['ema'].items()}, strict=True)
    model.eval().requires_grad_(False)
    del state
    save_json(output / 'resolved_eval_config.json', asdict(config))
    with torch.inference_mode():
        result = evaluate(model, config, candidate['step'], str(output), use_ema=True,
                          in_mem_eval_poster=False, eval_set_name=args.panel)
    elapsed = time.perf_counter() - started
    save_json(done, {'identity': identity, 'metrics': validate_metrics(output, rows, candidate['step'], args.panel),
                    'result': result, 'seconds': elapsed, 'outputs_per_second': len(rows) / elapsed})
    print('COMPLETE', args.candidate, args.panel, elapsed, flush=True)


if __name__ == '__main__':
    main()
