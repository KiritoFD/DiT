"""Arrange all Huizong eval rows from existing PNGs without altering samples."""

import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "docs/125/assets/clean57k_poster"
METRICS = ROOT / "docs/125/assets/clean57k_eval"
EVAL = METRICS / "eval_pair110.csv"
FIGURE_DIR = ROOT / "docs/method/figures/huizong"
LABELS = ("GT", "pair110@110k", "clean57k@112.5k", "clean57k@115k")
ARMS = (("pair110", "pair110"), ("clean112500", "112500"), ("clean115000", "115000"))
CELL = 256
HEADER = 118
ROW_HEIGHT = 318


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {int(row["idx"]): row for row in csv.DictReader(stream)}


def load_image(path):
    with Image.open(path) as image:
        if image.size != (CELL, CELL):
            raise ValueError(f"Expected 256x256 source: {path}: {image.size}")
        return image.convert("RGB")


def render(script, indices, name, data):
    output = FIGURE_DIR / f"{name}.png"
    canvas = Image.new("RGB", (CELL * len(LABELS), HEADER + ROW_HEIGHT * len(indices)), "white")
    draw = ImageDraw.Draw(canvas)
    font = str(ROOT / "tools/fonts/SimHei.ttf")
    title_font = ImageFont.truetype(font, 24)
    text_font = ImageFont.truetype(font, 16)
    draw.text((12, 8), f"宋徽宗{script} · 全{len(indices)}项固定评测对照", font=title_font, fill="#111827")
    draw.text((12, 42), "原样256×256像素；无裁切、配准或阈值化。eval200为复用开发面板，无独立测试。", font=text_font, fill="#374151")
    draw.text((12, 65), "草书槽未参加full-clean训练；格下为SSIM / Ink-IoU / Frag（Frag降低不等于修好）。", font=text_font, fill="#374151")
    for column, label in enumerate(LABELS):
        draw.text((column * CELL + 10, 92), label, font=text_font, fill="#111827")

    provenance = {"panel": "eval200fix", "writer": "宋徽宗", "script": script,
                  "n": len(indices), "indices": indices,
                  "protocol": "source 256x256 pixels; no resize, crop, registration, threshold or retouch",
                  "selection": "all rows for this writer and script in the fixed 200-row panel",
                  "training_data": "clean_v2_57k: 57074 rows, not v2 clean 48573",
                  "parent_checkpoint_sha256": "f3a27082dad814df76f5c2e9f798b7dc3e6f9dc16fc843b3544689198ea00588",
                  "endpoint_evidence": "docs/125/assets/clean57k_eval/complete_115000.json",
                  "metric_sources": [{"path": f"docs/125/assets/clean57k_eval/eval_{tag}.csv",
                                      "sha256": sha256(METRICS / f"eval_{tag}.csv")} for _, tag in ARMS],
                  "rows": []}
    for row_number, index in enumerate(indices):
        row = data["pair110"][index]
        y = HEADER + row_number * ROW_HEIGHT
        draw.text((8, y + 2), f"{row['calligrapher']} · {row['script']} · {row['char']} · idx={index} · img_id={row['img_id']}", font=text_font, fill="#111827")
        record = {"idx": index, "img_id": row["img_id"], "character": row["char"], "images": {}}
        gt_path = SOURCE / "pair110" / f"gt{index}.png"
        gt = load_image(gt_path)
        canvas.paste(gt, (0, y + 28))
        record["images"]["GT"] = {"path": gt_path.relative_to(ROOT).as_posix(), "sha256": sha256(gt_path)}
        for column, (arm, tag) in enumerate(ARMS, 1):
            metric = data[tag][index]
            if metric["img_id"] != row["img_id"]:
                raise ValueError(f"Metric identity mismatch at {index}: {tag}")
            if ImageChops.difference(gt, load_image(SOURCE / arm / f"gt{index}.png")).getbbox():
                raise ValueError(f"GT mismatch at {index}: {arm}")
            path = SOURCE / arm / f"g{index}.png"
            canvas.paste(load_image(path), (column * CELL, y + 28))
            caption = " / ".join(f"{float(metric[key]):.3f}" for key in ("ssim", "ink_iou", "frag_ratio"))
            draw.text((column * CELL + 16, y + 289), caption, font=text_font, fill="#374151")
            record["images"][LABELS[column]] = {"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path)}
        provenance["rows"].append(record)
        draw.line((0, y + ROW_HEIGHT - 5, CELL * len(LABELS), y + ROW_HEIGHT - 5), fill="#d1d5db", width=1)

    canvas.save(output, optimize=True)
    provenance["poster"] = {"path": output.relative_to(ROOT).as_posix(), "sha256": sha256(output), "bytes": output.stat().st_size}
    output.with_suffix(".json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output.relative_to(ROOT)} ({len(indices)} rows)")


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    data = {tag: load_rows(METRICS / f"eval_{tag}.csv") for _, tag in ARMS}
    for script, expected, name in (("楷", 9, "clean57k_huizong_kai9_pair110_1125_115k"),
                                    ("草", 12, "clean57k_huizong_cursive12_pair110_1125_115k")):
        indices = [idx for idx, row in data["pair110"].items() if row["calligrapher"] == "宋徽宗" and row["script"] == script]
        if len(indices) != expected:
            raise ValueError(f"Unexpected Huizong {script} panel size: {len(indices)}")
        render(script, sorted(indices), name, data)


if __name__ == "__main__":
    main()
