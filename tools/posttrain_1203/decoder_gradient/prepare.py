"""Freeze a CPU-audited training batch for the decoder-gradient diagnostic."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def metadata(path):
    record = dict(path=str(path), size=path.stat().st_size)
    if record['size'] <= 1024 * 1024:
        record['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    output = args.out.resolve()
    if output.exists():
        raise FileExistsError(f'Immutable diagnostic directory already exists: {output}')
    sys.path.insert(0, str(root))
    from src.utils.std_soft_glyph import StdSoftGlyphStore

    base = root / 'assets/flux-full'
    study = base / 'posttrain_1203'
    parent_spec_path = base / 'continue_100k.json'
    parent_spec = read_json(parent_spec_path)
    cfg = parent_spec['config']
    parent = base / 'runs/S4_top8_flux_full_100k/checkpoints/0100000.pt'
    marker = read_json(parent.with_suffix('.pt.done'))
    completion = read_json(parent.parent.parent / 'completion.json')
    assert marker['atomic'] is True and marker['step'] == 100000
    assert marker['size'] == parent.stat().st_size
    assert completion['step'] == completion['requested'] == 100000
    assert completion['stopped'] is False
    assert Path(completion['checkpoint']).resolve() == parent
    assert completion['checkpoint_sha256'] == marker['sha256']
    assert Path(cfg['output']).resolve() == parent.parent.parent
    train_csv = base / 'train_weighted_50k.csv'
    assert Path(cfg['data_csv']).resolve() == train_csv
    train = read_csv(train_csv)
    official_eval = read_json(study / 'eval_100k/complete.json')['identity']
    assert official_eval['checkpoint_sha256'] == marker['sha256']
    eval_csv = Path(official_eval['source_csv'])
    evaluation = read_csv(eval_csv)
    eval_ids = {int(row['img_id']) for row in evaluation}
    assert len(evaluation) == len(eval_ids) == 200
    id_counts = Counter(int(row['img_id']) for row in train)
    train_by_id = {int(row['img_id']): (index, row) for index, row in enumerate(train)}

    ocr_dir = study / 'literal_ocr_pilot_144'
    manifest_path = ocr_dir / 'manifest.json'
    prediction_path = ocr_dir / 'results/predictions.csv'
    protocol_path = ocr_dir / 'results/protocol.json'
    status = read_json(ocr_dir / 'results/status.json')
    protocol = read_json(protocol_path)
    assert status['state'] == 'complete' and status['processed'] == status['total']
    assert status['protocol_sha256'] == protocol['manifest_sha256']
    assert protocol['provider'] == 'CPUExecutionProvider'
    assert protocol['normalization'] == 'none; literal Unicode only'
    manifest = read_json(manifest_path)
    assert len(manifest) == len({int(row['img_id']) for row in manifest}) == 144
    manifest_by_id = {int(row['img_id']): row for row in manifest}
    review_path = study / 'literal_ocr_candidates_manifest.json'
    review = read_json(review_path)
    review_ids = {int(row['img_id']) for row in review['rows']}
    assert review['n'] == len(review['rows']) == len(review_ids) == 28
    target_gray = [row for row in read_csv(prediction_path)
                   if row['stage'] == 'target' and row['view'] == 'gray']
    assert len(target_gray) == len({int(row['img_id']) for row in target_gray}) == 144
    groups = defaultdict(list)
    for prediction in target_gray:
        iid = int(prediction['img_id'])
        source = manifest_by_id[iid]
        index, row = train_by_id[iid]
        assert id_counts[iid] == 1 and len(row['character']) == 1
        assert row['character'] == prediction['csv_character'] == source['character']
        assert row['calligrapher'] == prediction['calligrapher'] == source['calligrapher']
        assert row['script'] == prediction['script'] == source['script']
        assert Path(row['image_path']) == Path(prediction['image_path']) == Path(source['target_path'])
        assert prediction['manifest_sha256'] == protocol['manifest_sha256']
        if (row['script'] == '草' or iid in eval_ids or iid in review_ids
                or prediction['literal_ocr'] != row['character']
                or float(prediction['confidence']) < .9):
            continue
        groups[(row['calligrapher'], row['script'])].append(dict(
            **row, csv_row_index=index, ocr_confidence=float(prediction['confidence']),
            ocr_literal=prediction['literal_ocr']))
    observed_slots = {(row['calligrapher'], row['script']) for row in train if row['script'] != '草'}
    assert set(groups) == observed_slots
    for group in groups.values():
        group.sort(key=lambda row: int(row['img_id']))
    selected = []
    position = 0
    while len(selected) < 16:
        previous = len(selected)
        for slot in sorted(groups):
            if position < len(groups[slot]) and len(selected) < 16:
                selected.append(groups[slot][position])
        assert len(selected) > previous, 'Insufficient eligible literal-OCR rows'
        position += 1
    wanted = {int(row['img_id']) for row in selected}
    assert len(wanted) == 16 and not wanted & (eval_ids | review_ids)

    writer_map = {int(k): int(v) for k, v in read_json(Path(cfg['callig_remap_json'])).items()}
    script_map = {int(k): int(v) for k, v in read_json(Path(cfg['font_remap_json'])).items()}
    store = StdSoftGlyphStore(cfg['std_soft_root'], is_train=False, strict=True,
                             preload=False, eval_sigma=cfg['std_soft_eval_sigma'])
    store.assert_coverage([(int(row['script_id']), row['character']) for row in selected],
                          label='frozen decoder-gradient batch')
    for row in selected:
        image_path = Path(row['image_path'])
        with Image.open(image_path) as image:
            assert image.format == 'PNG' and image.size == (256, 256)
            image.verify()
        glyph = store.get(int(row['script_id']), row['character']).numpy()
        assert np.isfinite(glyph).all() and glyph.min() >= 0 and glyph.max() <= 1
        assert glyph.sum() > 0 and glyph.shape == (1, 64, 64)
        writer = writer_map[int(row['calligrapher_id'])]
        script = script_map[int(row['script_id'])]
        assert 0 <= writer < cfg['num_writers'] and 0 <= script < cfg['num_scripts']
        row.update(basename=image_path.name, writer_id=writer, model_script_id=script,
                   literal_codepoints=[f'U+{ord(char):04X}' for char in row['character']],
                   std_key=[int(row['script_id']), row['character']])
    latent_hits = defaultdict(list)
    shards = sorted(Path(cfg['latent_shards_dir']).glob('shard_*.npz'))
    assert shards, 'Missing latent shard index'
    for shard_path in shards:
        with np.load(shard_path, allow_pickle=False) as shard:
            ids, names = shard['img_ids'], shard['names']
            assert len(ids) == len(names)
            for offset, iid in enumerate(ids):
                if int(iid) in wanted:
                    latent_hits[int(iid)].append((shard_path, offset, str(names[offset])))
    for row in selected:
        hits = latent_hits[int(row['img_id'])]
        assert len(hits) == 1, f'Expected exactly one latent identity: {row["img_id"]}'
        shard_path, offset, name = hits[0]
        assert name == row['basename']
        row.update(latent_shard=str(shard_path), latent_offset=offset)

    inputs = [parent_spec_path, train_csv, eval_csv, manifest_path,
              prediction_path, protocol_path, review_path, Path(cfg['callig_remap_json']),
              Path(cfg['font_remap_json']), Path(cfg['std_soft_root']) / 'index.csv']
    spec = dict(version=1, experiment='fixed16_decoder_gradient_1203',
                created_at=datetime.now(timezone.utc).isoformat(), root=str(root),
                parent_checkpoint=str(parent), parent_marker=marker,
                parent_config=cfg, parent_identity=parent_spec['identity'], rows=selected,
                inputs=[metadata(path) for path in inputs], seed=120322,
                batch=16, microbatch=2, image_l1_weight=.01,
                time_bins=[[.1, .3], [.3, .7], [.7, .9]],
                virtual_arms=['fm', 'l1', 'combined'], relative_parameter_step=1e-6,
                virtual_update='same raw weights; equal L2 parameter-step normalized gradients',
                criterion='diagnostic only: move paired target geometry, improve raw image L1, '
                          'and avoid ink thickening; no model acceptance',
                future_primary='character-cluster paired Ink-IoU',
                future_harm_margins=dict(lpips=.005, skel_iou=.001, ink_abs_error=.05,
                                         frag_abs_error=.1, hole_abs_error=.01,
                                         near_blank_rate=.01),
                accepted_model=False, independent_holdout=False, save_weights=False,
                limitations='Training samples selected using uncalibrated literal OCR triage; '
                            'OCR is not label authority, no heldout or generalization evidence; '
                            'no data edits, no image/latent/weight hashing')
    audit = dict(state='passed_cpu_identity', selected=16, slots=dict(
        ('/'.join(key), count) for key, count in Counter(
            (row['calligrapher'], row['script']) for row in selected).items()),
        eval200_overlap=0, fixed28_overlap=0, parent_marker_consistent=True,
        csv_png_latent_std_remaps_consistent=True, latent_arrays_read=False,
        cuda_used=False, images_latents_weights_hashed=False, accepted_model=False)
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (('spec.json', spec), ('audit.json', audit)):
        with (output / name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
    print(json.dumps(dict(output=str(output), **audit), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
