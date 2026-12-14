"""Build source-grouped single-character classifier panels from provenance master."""
import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


WRITERS = ['颜真卿', '王羲之', '欧阳询', '宋徽宗', '苏轼', '黄庭坚', '怀素', '米芾']
SCRIPTS = ['楷', '行', '草']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--master', required=True, type=Path)
    parser.add_argument('--train-csv', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=90)
    args = parser.parse_args()
    rows = list(csv.DictReader(args.master.open(encoding='utf-8-sig', newline='')))
    polarity_by_id = {r['img_id']: r['is_inverted'] for r in csv.DictReader(args.train_csv.open(encoding='utf-8-sig', newline=''))}
    candidates, quarantine = [], []
    for row in rows:
        if row['writer'] not in WRITERS or row['script'] not in SCRIPTS:
            continue
        if not row['source_work'].strip():
            quarantine.append(dict(img_id=row['img_id'], reason='unknown_work'))
            continue
        if row['jdj_multi_char'] == '1':
            quarantine.append(dict(img_id=row['img_id'], reason='multi_character_source'))
            continue
        group = row['work_hash']
        candidates.append((row, group))
    # Exact scan slices are the lowest reliable work unit; ambiguous collection titles are not identities.
    parent = list(range(len(candidates)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owners = {}
    for i, (row, _) in enumerate(candidates):
        identity = row['work_hash']
        if identity in owners:
            parent[find(i)] = find(owners[identity])
        else:
            owners[identity] = i
    components = defaultdict(list)
    component_for = {}
    for i, pair in enumerate(candidates):
        components[find(i)].append(pair)
        component_for[pair[0]['img_id']] = find(i)
    rng = random.Random(args.seed)
    split_for = {}
    split_target = {'train': .8, 'val_source': .1, 'test_source': .1}
    component_rows = list(components.values())
    rng.shuffle(component_rows)
    component_rows.sort(key=len, reverse=True)
    writers = sorted({WRITERS.index(row['writer']) for row, _ in candidates})
    slot_sizes = {w: sum(WRITERS.index(row['writer']) == w for row, _ in candidates) for w in writers}
    slot_targets = {name: {w: slot_sizes[w] * split_target[name] for w in writers} for name in split_target}
    counts = {name: defaultdict(int) for name in split_target}
    totals = {w: slot_sizes[w] for w in writers}
    for component in sorted(component_rows, key=lambda group: (
            min(slot_sizes[WRITERS.index(r['writer'])] for r, _ in group), -len(group))):
        component_counts = defaultdict(int)
        for row, _ in component:
            component_counts[WRITERS.index(row['writer'])] += 1
        rare = min(component_counts, key=lambda w: totals[w])
        if counts['train'][rare] < totals[rare] * .95:
            label = 'train'
        else:
            label = min(('val_source', 'test_source'), key=lambda name: sum(
                counts[name][w] / max(slot_targets[name][w], 1) for w in writers))
        for row, _ in component:
            split_for[row['img_id']] = label
            counts[label][WRITERS.index(row['writer'])] += 1
    eval_chars = {r['character'] for r in csv.DictReader(open('/root/Workspace/DiT/assets/remote96_eval_20261121/eval/eval_test200.csv', encoding='utf-8-sig'))}
    eval_groups = {component_for[row['img_id']] for row, _ in candidates
                   if row['character_literal'] in eval_chars}
    protocol = []
    components_by_root = {find(i): f"group_{k:05d}" for k, i in enumerate(sorted({find(i) for i in range(len(candidates))}))}
    for row, _ in candidates:
        source_split = split_for[row['img_id']]
        split = source_split
        group = component_for[row['img_id']]
        if group in eval_groups:
            split = 'excluded_eval_source_group'
        elif row['character_literal'] in eval_chars:
            split = 'excluded_eval_character'
        invert = int(polarity_by_id[row['img_id']])
        protocol.append(dict(img_id=row['img_id'], image_path=row['cleaned_path'], vae_image_path='', raw_vae_image_path='',
                             writer_id=WRITERS.index(row['writer']), script_id=SCRIPTS.index(row['script']),
                             raw_script_id={'楷': 0, '行': 3, '草': 8}[row['script']], character=row['character_literal'],
                             source_group=components_by_root[component_for[row['img_id']]],
                             domain='cleaned', split=split, invert_polarity=invert,
                             raw_image_path=row['raw_scan_path'], raw_invert_polarity=''))
    args.output.mkdir(parents=True, exist_ok=True)
    def write(name, data):
        if not data:
            raise ValueError(f'Empty classifier panel: {name}')
        path = args.output / name
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader(); writer.writerows(data)
        return hashlib.sha256(path.read_bytes()).hexdigest()
    names = ['train', 'val_source', 'test_source']
    hashes = {}
    for name in names:
        hashes[name] = write(name + '.csv', [r for r in protocol if r['split'] == name])
    write('quarantine.csv', quarantine)
    remap = {str(i): i for i in range(8)}
    (args.output / 'callig_remap.json').write_text(json.dumps(remap, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.output / 'font_remap.json').write_text(json.dumps({'0': 0, '3': 1, '8': 2}, indent=2), encoding='utf-8')
    summary = dict(rows=len(protocol), components=len(components), unknown_or_multichar_quarantined=len(quarantine),
                   splits={name: sum(r['split'] == name for r in protocol) for name in names},
                   source_groups_by_writer={w: len({component_for[r['img_id']] for r, _ in candidates if r['writer'] == w}) for w in WRITERS},
                   eval_characters_excluded=len(eval_chars), panels_sha256=hashes)
    (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    slots = {(r['writer'], r['script']) for r, _ in candidates}
    slot_counts = {f'{writer}/{script}': sum(r['writer'] == writer and r['script'] == script for r, _ in candidates)
                   for writer, script in sorted(slots)}
    (args.output / 'protocol.json').write_text(json.dumps(dict(seed=args.seed,
        writer_remap={name: i for i, name in enumerate(WRITERS)},
        script_remap={name: i for i, name in enumerate(SCRIPTS)},
        writer_script_mask=[[int((w, s) in slots) for w in WRITERS] for s in SCRIPTS],
        slot_counts=slot_counts,
        source_group_rule='exact verified source work scan path work_hash; collection titles are not treated as work identity',
        excluded='unknown work, multi-character raw scan, and all exact scan groups containing a fixed eval200 character'),
        ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
