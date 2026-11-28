# -*- coding: utf-8 -*-
"""Build std_bbox64 for new8 from-scratch protocol, using the canonical renderer.

For each unique (raw script_id, character) in train.csv:
  · 楷 0 / 行 3 / 隶 11 -> configured TTF cascade (script 11 uses 隶 faces)
  · 草 8               -> use 行 faces as a *content prior* (explicitly recorded:
                          草 has no dedicated TTF; this is NOT a cursive style claim)
Coverage failures are fatal, so training never silently gets a zero glyph.
"""
import argparse, csv, json, os, collections
from pathlib import Path
from src.utils.std_soft_glyph import (FontCoverage, load_font_config,
                                      render_base_mask, sha256_file)

p = argparse.ArgumentParser()
p.add_argument('--csv', default='assets/new8_20261115/train.csv')
p.add_argument('--font-config', default='configs/std_soft_fonts.json')
p.add_argument('--out', default='assets/new8_20261115/std_bbox64')
a = p.parse_args()

_, specs, _ = load_font_config(a.font_config)
faces = {sid: spec['faces'] for sid, spec in specs.items()}
# raw id 11 (隶) reuses the configured script-4 face list; raw 8 (草) reuses 行(3)
faces[11] = faces.get(4, [])
faces[8] = faces.get(3, [])
if not faces[0] or not faces[3] or not faces[8] or not faces[11]:
    raise RuntimeError(f'font faces unresolved: {[(k,len(v)) for k,v in faces.items()]}')

pairs = set()
with open(a.csv, encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        if len(r['character']) == 1:
            pairs.add((int(r['script_id']), r['character']))

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
cov = FontCoverage(); rendered = {}; index = []; unavailable = []
for sid, char in sorted(pairs):
    style = sid if sid in faces else 0
    face = cov.choose(faces[style], char)
    if face is None:
        unavailable.append((sid, char)); continue
    token = (face.path, face.face, char)
    if token not in rendered:
        rendered[token] = render_base_mask(char, face, output_size=64)
    rel = Path(str(sid)) / f'U+{ord(char):05X}.png'
    dest = out / rel; dest.parent.mkdir(parents=True, exist_ok=True)
    rendered[token].save(dest)
    index.append(dict(script_id=sid, character=char, path=rel.as_posix(),
                      font_path=face.path, font_face=face.face,
                      std_style_source=('cursive_content_prior_xing' if sid == 8
                                        else ('matched' if sid in (0, 3, 11) else 'regular_content_prior'))))
if unavailable:
    raise RuntimeError(f'{len(unavailable)} (script,char) pairs have no font coverage: {unavailable[:10]}')

with open(out / 'index.csv', 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['script_id', 'character', 'path', 'font_path', 'font_face', 'std_style_source'])
    w.writeheader(); w.writerows(index)
prov = dict(geometry='true_ink_bbox_fit256_aspect_preserved -> BOX64',
            stored_blur_sigma=0,
            script_ids={'楷': 0, '行': 3, '草': 8, '隶': 11},
            unknown_style_std='草 uses 行 TTF as content prior, NOT a cursive style claim',
            fonts={x.path: sha256_file(x.path) for x in {f for (_sid, ch, f, s) in []}} )
prov['fonts'] = {rec['font_path']: sha256_file(rec['font_path']) for rec in index}
(out / 'provenance.json').write_text(json.dumps(prov, ensure_ascii=False, indent=2), encoding='utf-8')
print('pairs', len(pairs), 'rendered', len(index), 'unavailable', len(unavailable))
print('faces', {k: len(v) for k, v in faces.items()})
print('out', a.out)
