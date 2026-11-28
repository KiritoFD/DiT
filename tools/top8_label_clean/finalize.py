"""Publish exact-agreement counts and current-label training manifests without starting training."""
from pathlib import Path
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import random
import tarfile
import io
import os
import time

from audit import read_csv, write_json


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--watch-pid', type=int)
    args = parser.parse_args()
    out = args.output
    if args.watch_pid:
        while not (out / 'summary.json').exists():
            os.kill(args.watch_pid, 0)
            time.sleep(10)
    status = json.loads((out / 'summary.json').read_text())
    assert status['state'] == 'complete' and status['processed'] == status['total']
    repo = Path('/root/Workspace/DiT')
    jdj = repo.parent / 'jdj'
    original = read_csv(repo / 'assets/top8_merged_20261127/train_merged.csv')
    fields = list(original[0])
    raw_rows = read_csv(jdj / 'top8_images_20261127/images.csv')
    raw = {row['relative_path']: row for row in raw_rows}
    source_groups = defaultdict(list)
    for row in raw_rows:
        source_groups[row['source_path']].append(row)
    conflict = {r['relative_path'] for group in source_groups.values()
                if len({r['author'] for r in group}) > 1 for r in group}
    pps = read_csv(out / 'pp_predictions.csv')
    predictions = {r['relative_path']: r for r in pps
                   if not any('草' in s for s in json.loads(raw[r['relative_path']]['script']))}
    assert len(predictions) == status['total'], (len(predictions), status['total'])
    char_ids = {r['character']: int(r['character_id']) for r in original}
    std = {(r['script_id'], r['character']) for r in read_csv(
        repo / 'assets/top8_merged_20261127/std_bbox64/index.csv')}
    old = []
    exact = []
    stable = []
    strict = []
    cursive = []
    rejected = []
    counts = defaultdict(Counter)
    source_conflicts = Counter()
    corrected = Counter()
    for row in original:
        writer = row['calligrapher']
        if row['source'] != 'jdj_bc20261127_crop':
            old.append(dict(row)); counts[writer]['old_anchor'] += 1
            continue
        counts[writer]['new_before'] += 1
        relative = str(Path(row['image_path']).relative_to(jdj / 'top8_binary_clean_256_crop'))
        if row['script'] == '草':
            counts[writer]['cursive_before'] += 1
            if relative in conflict:
                rejected.append(dict(relative_path=relative, author=writer, character=row['character'],
                                     reason='conflicting_writer_for_same_source_image'))
                source_conflicts['conflicting_writer_for_same_source_image'] += 1
            else:
                cursive.append(dict(row))
                counts[writer]['cursive_retained_without_ocr'] += 1
            continue
        prediction = predictions.get(relative)
        if not prediction:
            continue
        counts[writer]['original_duguang_exact'] += 1
        current = dict(row)
        char = prediction['prediction']
        if char not in char_ids:
            char_ids[char] = max(char_ids.values())+1
        current.update(character=char, character_id=str(char_ids[char]))
        if prediction['exact_gray'] == '1':
            exact.append(current); counts[writer]['exact_gray'] += 1
        if prediction['exact_both'] == '1':
            stable.append(current); counts[writer]['exact_both'] += 1
        if prediction['strict_high_confidence'] != '1':
            continue
        counts[writer]['strict_ocr'] += 1
        reasons = []
        if relative in conflict:
            reasons.append('conflicting_writer_for_same_source_image')
        if float(prediction['red_fraction']) > .08:
            reasons.append('red_ink_or_stamp_candidate')
        if (row['script_id'], char) not in std:
            reasons.append('no_exact_STD_for_character_and_script')
        if reasons:
            rejected.append(dict(relative_path=relative, author=writer, character=char,
                                 reason=';'.join(reasons)))
            source_conflicts.update(reasons)
            continue
        strict.append(current)
        counts[writer]['strict_available'] += 1
        corrected[writer] += char != row['character']
    manifests = out / 'manifests'
    manifests.mkdir(exist_ok=True)
    for name, records in [('agreement_all.csv', exact), ('agreement_stable.csv', stable),
                          ('train_strict_new.csv', strict), ('train_cursive_no_ocr.csv', cursive)]:
        write_csv(manifests / name, records, fields)
    # Keep the original 16k anchor distinct: it has not passed this new-data triple filter.
    write_csv(manifests / 'old_anchor.csv', old, fields)
    write_csv(out / 'quarantine.csv', rejected, ['relative_path', 'author', 'character', 'reason'])
    cids = {int(r['character_id']) for r in strict+cursive+old}
    write_json(out / 'char_remap.json', {str(cid):i for i,cid in enumerate(sorted(cids))})
    aggregate = dict(sum(counts.values(), Counter()))
    report = dict(state='complete', original_export=306657, current_new_training=306114,
                  first_ocr_candidates=status['total'], raw_ocr_totals=status['totals'],
                  training_rows=aggregate, by_writer={w:dict(c) for w,c in counts.items()},
                  quarantine_reasons=dict(source_conflicts),
                  current_label_changes=sum(corrected.values()), changes_by_writer=dict(corrected),
                  usable_new=len(strict), unchanged_old_anchor=len(old),
                  usable_with_old_anchor=len(strict)+len(old),
                  cursive_retained_without_ocr=len(cursive),
                  combined_non_cursive_strict_cursive_and_anchor=len(strict)+len(cursive)+len(old),
                  cursive_policy='retain current labels; only isolate source-image writer attribution conflicts; no OCR gate',
                  unique_characters=len({r['character'] for r in strict}),
                  unique_characters_with_anchor=len({r['character'] for r in strict+old}),
                  scripts=dict(Counter(r['script'] for r in strict)),
                  writer_scripts={w:dict(Counter(r['script'] for r in strict if r['calligrapher']==w))
                                  for w in sorted(counts)},
                  labels='current selected exact character only; no old-label columns',
                  latent_reuse='image paths and img_ids unchanged; existing latent cache remains valid',
                  limitation='OCR agreement is content evidence, not proof of writer attribution or calligraphy quality',
                  training_started=False,
                  files={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in manifests.glob('*.csv')})
    write_json(out / 'final_counts.json', report)
    rng = random.Random(1127)
    selected = []
    for writer in sorted(counts):
        group = [r for r in strict if r['calligrapher']==writer]
        for row in rng.sample(group, min(8, len(group))):
            relative = str(Path(row['image_path']).relative_to(jdj/'top8_binary_clean_256_crop'))
            selected.append(dict(row, raw_path=raw[relative]['path'], relative_path=relative,
                                 pp=predictions[relative]))
    write_json(out / 'samples.json', selected)
    with tarfile.open(out / 'delivery.tgz', 'w:gz') as archive:
        for path in (out/'final_counts.json', out/'summary.json', out/'protocol.json', out/'samples.json', out/'char_remap.json'):
            archive.add(path, path.name)
        for path in manifests.glob('*.csv'):
            archive.add(path, str(path.relative_to(out)))
        for i, row in enumerate(selected):
            archive.add(row['image_path'], f'samples/{i:02d}.png')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
