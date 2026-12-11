"""Build an inference-only Top8 STD store covering all 8,105 common characters."""

import csv
import filecmp
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path('/root/Workspace/DiT')
STD_MODULE = ROOT / 'src/utils/std_soft_glyph.py'
BASE = ROOT / 'assets/top8_merged_20261127/std_bbox64'
CHARSET = ROOT / 'tools/charsets/std_8105.txt'
TARGET = ROOT / 'assets/serving/std_bbox64_8105_v1'
FONTS = Path('/root/Workspace/DiT/tools/fonts')
spec = importlib.util.spec_from_file_location('_serving_std_soft_glyph', STD_MODULE)
std_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = std_module
spec.loader.exec_module(std_module)
FontCoverage = std_module.FontCoverage
FontFace = std_module.FontFace
StdSoftGlyphStore = std_module.StdSoftGlyphStore
render_base_mask = std_module.render_base_mask
NOTO = FontFace('/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc', 2)
CASCADES = {
    0: [FontFace(str(FONTS / 'simkai.ttf')), NOTO],
    3: [FontFace(str(FONTS / 'STXINGKA.TTF')),
        FontFace(str(FONTS / 'candidate_fonts/FZSTK.TTF')),
        FontFace(str(FONTS / 'simkai.ttf')), NOTO],
    8: [FontFace(str(FONTS / 'candidate_fonts/MaShanZheng-Regular.ttf')),
        FontFace(str(FONTS / 'candidate_fonts/ZhiMangXing-Regular.ttf')),
        FontFace(str(FONTS / 'candidate_fonts/FZSTK.TTF')),
        FontFace(str(FONTS / 'simkai.ttf')), NOTO],
}


def main():
    if TARGET.exists():
        raise FileExistsError(TARGET)
    chars = [line.strip() for line in CHARSET.read_text(encoding='utf-8-sig').splitlines()]
    if len(chars) != 8105 or len(set(chars)) != 8105 or any(len(ch) != 1 for ch in chars):
        raise ValueError('The 8105-character list is incomplete or duplicated')
    with (BASE / 'index.csv').open(encoding='utf-8-sig', newline='') as handle:
        old_rows = list(csv.DictReader(handle))
    old = {(int(row['script_id']), row['character']) for row in old_rows}
    if len(old) != len(old_rows):
        raise ValueError('Duplicate keys in the original STD index')
    required = {(sid, ch) for sid in CASCADES for ch in chars}
    missing = sorted(required - old)
    coverage = FontCoverage()
    selected = {(sid, ch): coverage.choose(CASCADES[sid], ch) for sid, ch in missing}
    uncovered = [key for key, face in selected.items() if face is None]
    if uncovered:
        raise ValueError(f'No font covers {len(uncovered)} STD keys: {uncovered[:20]}')

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    work = TARGET.with_name(TARGET.name + f'.building_{os.getpid()}')
    shutil.copytree(BASE, work)
    rows = [dict(script_id=row['script_id'], character=row['character'], path=row['path'],
                 font_path='', font_face='', source='original_png_preserved') for row in old_rows]
    counts = Counter()
    for i, ((sid, ch), face) in enumerate(selected.items(), 1):
        rel = f'{sid}/U+{ord(ch):05X}.png'
        path = work / rel
        render_base_mask(ch, face, output_size=64).save(path)
        rows.append(dict(script_id=sid, character=ch, path=rel,
                         font_path=face.path, font_face=face.face, source='8105_inference_supplement'))
        counts[f'{sid}:{face.label}'] += 1
        if i % 500 == 0 or i == len(selected):
            print(f'rendered {i}/{len(selected)}', flush=True)

    with (work / 'index.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['script_id', 'character', 'path',
                                                     'font_path', 'font_face', 'source'])
        writer.writeheader()
        writer.writerows(rows)
    fonts = sorted({face for faces in CASCADES.values() for face in faces}, key=lambda f: f.label)
    provenance = {
        'version': 1,
        'scope': 'inference_only; original training STD and checkpoints unchanged',
        'charset': str(CHARSET),
        'charset_sha256': hashlib.sha256(CHARSET.read_bytes()).hexdigest(),
        'charset_characters': len(chars),
        'scripts': sorted(CASCADES),
        'base_index': str(BASE / 'index.csv'),
        'base_index_sha256': hashlib.sha256((BASE / 'index.csv').read_bytes()).hexdigest(),
        'base_keys': len(old),
        'added_keys': len(selected),
        'total_keys': len(rows),
        'geometry': 'render_base_mask: 512px .79 font ratio, ink bbox fit256, BOX to64',
        'polarity': 'ink=255, background=0; blur sigma=0.65 at runtime',
        'font_cascades': {str(sid): [face.label for face in faces]
                          for sid, faces in CASCADES.items()},
        'fonts': [{'path': face.path, 'face': face.face, 'size': Path(face.path).stat().st_size}
                  for face in fonts],
        'new_key_font_counts': dict(counts),
        'style_boundary': 'new-key font selection is a documented approximation, not identical to training STD',
    }
    (work / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2),
                                          encoding='utf-8')
    for row in old_rows:
        if not filecmp.cmp(BASE / row['path'], work / row['path'], shallow=False):
            raise ValueError(f'Original STD PNG changed: {row["path"]}')
    store = StdSoftGlyphStore(str(work), preload=False, strict=True)
    if len(store) != len(rows) or store.missing(required):
        raise ValueError('Published STD coverage validation failed')
    work.rename(TARGET)
    print(json.dumps({'target': str(TARGET), 'base_keys': len(old),
                      'added_keys': len(selected), 'total_keys': len(rows),
                      '鹭': all(not store.missing([(sid, '鹭')]) for sid in CASCADES),
                      '飞': all(not store.missing([(sid, '飞')]) for sid in CASCADES)},
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
