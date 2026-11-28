#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MOSS-Calli glyph bank：(script_id, character) -> 64x64 soft-mask PNG。

复用 src/utils/std_soft_glyph.py 的 render_base_mask / soften 约定：
  字体按 script 级联（首个覆盖该字的字体胜出），bbox 归一化 fit256 -> BOX 64。
  存的是**未模糊** base mask；sigma 模糊在训练侧按网格 materialize
  （同 StdSoftGlyphStore 约定：train sigma∈[0.4,1.0]，eval sigma=0.65）。

输出：
  <out>/index.csv   script_id,character,path,font_path,font_face,std_style_source
  <out>/<script_id>/U+XXXXX.png
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.std_soft_glyph import FontFace, render_base_mask  # noqa: E402

# 96 上 tools/fonts 实际可用字体；按书体给级联（无专属字体的书体用楷体兜底）
FONT_DIR = Path(__file__).resolve().parents[2] / "tools" / "fonts"
SCRIPT_FONTS = {
    0:  ["simkai.ttf", "SimHei.ttf"],                                  # 六体
    1:  ["simkai.ttf", "SimHei.ttf"],                                  # 其他
    2:  ["simkai.ttf", "SimHei.ttf"],                                  # 印
    3:  ["simkai.ttf", "SimHei.ttf"],                                  # 楷
    4:  ["simkai.ttf", "SimHei.ttf"],                                  # 甲骨
    5:  ["simkai.ttf", "SimHei.ttf"],                                  # 石
    6:  ["simkai.ttf", "SimHei.ttf"],                                  # 简
    7:  ["simkai.ttf", "SimHei.ttf"],                                  # 篆
    8:  ["MaShanZheng-Regular.ttf", "LongCang-Regular.ttf",
         "simkai.ttf", "SimHei.ttf"],                                  # 草
    9:  ["STXINGKA.TTF", "MaShanZheng-Regular.ttf", "LongCang-Regular.ttf",
         "simkai.ttf", "SimHei.ttf"],                                  # 行
    10: ["simkai.ttf", "SimHei.ttf"],                                  # 金
    11: ["SIMLI.TTF", "simkai.ttf", "SimHei.ttf"],                     # 隶
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path,
                    help="train_clean.csv（取全部 (script_id,character) 对）")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--font-dir", type=Path, default=FONT_DIR)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    pairs = set()
    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            ch = (r.get("character") or "").strip()
            try:
                sid = int(r["script_id"])
            except (TypeError, ValueError):
                continue
            if len(ch) == 1:
                pairs.add((sid, ch))
    pairs = sorted(pairs)
    if args.limit:
        pairs = pairs[: args.limit]
    print(f"[glyph] pairs={len(pairs)}", flush=True)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.csv"
    done = set()
    if index_path.exists():
        with open(index_path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                done.add((int(r["script_id"]), r["character"]))

    # 预载字体对象（FontFace(path, face_index)）
    faces = {}
    for sid, names in SCRIPT_FONTS.items():
        for name in names:
            p = args.font_dir / name
            if p.is_file() and str(p) not in faces:
                faces[str(p)] = FontFace(str(p), 0)

    mode = "a" if index_path.exists() else "w"
    n_new = n_skip = n_fail = 0
    with open(index_path, mode, newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if mode == "w":
            w.writerow(["script_id", "character", "path", "font_path",
                        "font_face", "std_style_source"])
        for i, (sid, ch) in enumerate(pairs):
            if (sid, ch) in done:
                n_skip += 1
                continue
            sdir = out / str(sid)
            sdir.mkdir(exist_ok=True)
            rel = f"{sid}/U+{ord(ch):05X}.png"
            rendered = None
            used = None
            for name in SCRIPT_FONTS.get(sid, ["simkai.ttf", "SimHei.ttf"]):
                fp = args.font_dir / name
                face = faces.get(str(fp))
                if face is None:
                    continue
                try:
                    img = render_base_mask(ch, face, render_size=512,
                                           output_size=64)
                except Exception:
                    continue
                arr = np.asarray(img, dtype=np.uint8)
                if arr.sum() < 255 * 8:
                    continue
                rendered, used = img, (str(fp), name)
                break
            if rendered is None:
                n_fail += 1
                continue
            rendered.save(sdir / f"U+{ord(ch):05X}.png")
            w.writerow([sid, ch, rel, used[0], 0, "moss_calli_cascade"])
            n_new += 1
            if (i + 1) % 1000 == 0:
                print(f"[glyph] {i+1}/{len(pairs)} new={n_new} fail={n_fail}",
                      flush=True)
    print(f"[glyph] done new={n_new} skip={n_skip} fail={n_fail}", flush=True)
    meta = {"out": str(out), "pairs": len(pairs), "new": n_new,
            "fail": n_fail,
            "script_fonts": {str(k): v for k, v in SCRIPT_FONTS.items()}}
    (out / "provenance.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
