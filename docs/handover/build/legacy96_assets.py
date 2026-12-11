"""Display frozen 96 test200 PNGs and audit small metadata; no inference."""
import csv
import hashlib
import json
import pickletools
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "assets/remote96_eval_20261121"
OUT = ROOT / "docs/handover/assets/deployment/legacy96"
COLUMNS = [
    ("原灰度 GT", "gt_raw"), ("二值 GT", "gt_binary"),
    ("S4 binary20k", "samples/base20k"), ("S4 binary30k", "samples/base30k"),
    ("怀素 FLUX +750", "samples/flux_w6_0750"),
    ("怀素 FLUX +1000", "samples/flux_w6_1000"),
]


def checkpoint_metadata(path, expected):
    with zipfile.ZipFile(path) as archive:
        info = next(i for i in archive.infolist() if i.filename.endswith("/data.pkl"))
        data = archive.read(info)
        operations = list(pickletools.genops(data))
        values = {}
        for i, (operation, key, _) in enumerate(operations):
            if operation.name not in {"BINUNICODE", "SHORT_BINUNICODE"} or key not in expected:
                continue
            value_op, value, _ = next(o for o in operations[i + 1:] if o[0].name not in {"BINPUT", "LONG_BINPUT", "MEMOIZE"})
            assert value_op.name in {"BININT", "BININT1", "BININT2", "BINFLOAT", "BINUNICODE"}
            values[key] = value
        assert values == expected, (path, values)
        return {
            "path": str(path.relative_to(ROOT)), "size": path.stat().st_size,
            "metadata": values, "zip_members": len(archive.infolist()),
            "data_pickle_bytes": len(data),
            "data_pickle_sha256": hashlib.sha256(data).hexdigest(),
            "validation": "ZIP directory and static pickle opcode inspection; no tensor load or checkpoint hash",
        }


def poster(rows, filename):
    left, stride, top, height, size = 250, 234, 112, 244, 220
    canvas = Image.new("RGB", (1688, top + len(rows) * height + 76), "white")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 28)
    text = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
    small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    draw.text((14, 12), "96 S4 Top8 · 历史 test200 · 固定同图同噪声对照", font=title, fill="#20364a")
    draw.text((14, 54), "EMA / Heun50 / CFG1 / noise = 90 + img_id · 历史协议，独立于新版统一评测", font=small, fill="#687989")
    for j, (label, _) in enumerate(COLUMNS):
        draw.text((left + j * stride, 86), label, font=small, fill="#20364a")
    for i, row in enumerate(rows):
        y = top + i * height
        draw.multiline_text((14, y + 58), f"{row['calligrapher']} / {row['script']}\n{row['character']} · ID {row['img_id']}", font=text, fill="#20364a", spacing=10)
        for j, (_, directory) in enumerate(COLUMNS):
            path = BASE / "eval" / directory / f"{row['img_id']}.png"
            with Image.open(path) as source:
                assert source.size == (256, 256), path
                tile = source.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
            x = left + j * stride
            canvas.paste(tile, (x, y))
            draw.rectangle((x - 1, y - 1, x + size, y + size), outline="#ccd4dc", width=1)
    bottom = top + len(rows) * height + 2
    draw.text((14, bottom), "完整源图仅作 RGB 显示转换与缩放；无裁切、配准、阈值、修复、推理或图片 hash。", font=small, fill="#687989")
    draw.text((14, bottom + 30), "+750 / +1000 从 binary20k EMA 分叉，累计 20750 / 21000；binary30k 是独立基模快照。", font=small, fill="#687989")
    canvas.save(OUT / filename)
    return {"path": str((OUT / filename).relative_to(ROOT)), "size": canvas.size, "sample_ids": [r["img_id"] for r in rows]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = BASE / "eval/eval_test200.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 200 and len({r["img_id"] for r in rows}) == 200
    selected = []
    for writer in ["颜真卿", "王羲之", "欧阳询", "宋徽宗", "苏轼", "黄庭坚", "怀素", "米芾"]:
        writer_rows = [r for r in rows if r["calligrapher"] == writer]
        eligible = [r for r in writer_rows if r["script"] != "草"] or writer_rows
        selected.append(min(eligible, key=lambda r: int(r["img_id"])))
    for writer in ["宋徽宗", "怀素", "黄庭坚"]:
        eligible = [r for r in rows if r["calligrapher"] == writer and r not in selected]
        selected.append(min(eligible, key=lambda r: int(r["img_id"])))
    assert [r["img_id"] for r in selected] == ["360987", "233790", "204638", "313932", "285160", "367756", "156055", "278342", "313990", "156065", "367090"]
    common = {"num_writers": 8, "num_scripts": 3, "vae_scaling_factor": .17382337054525954, "vae_shift_factor": 1.227033472576295}
    base_path = ROOT / "rescue_96_20261117/S4_binary_0030000.pt"
    binary = checkpoint_metadata(base_path, {**common, "train_steps": 30000})
    marker = json.loads(base_path.with_suffix(".pt.done").read_text(encoding="utf-8"))
    assert marker["step"] == 30000 and marker["atomic"] and marker["size"] == binary["size"]
    binary["publication_marker"] = marker
    variants = [binary]
    manifest = json.loads((BASE / "selected_manifest.json").read_text(encoding="utf-8"))
    for variant, update in [("flux_w6_0750", 750), ("flux_w6_1000", 1000)]:
        path = BASE / "checkpoints" / f"{variant}.pt"
        identity = checkpoint_metadata(path, {**common, "train_steps": 20000 + update, "writer": 6, "update": update, "source": "assets/new8_20261115/runs/S4_binary_scratch/checkpoints/0020000.pt"})
        entry = next(e for e in manifest["files"] if e["local"] == f"checkpoints/{variant}.pt")
        assert entry["size"] == identity["size"]
        identity["historical_source_path"] = entry["remote"]
        identity["publication_marker"] = None
        variants.append(identity)
    posters = [poster(selected, "history.png"), poster(selected[:6], "history_1.png"), poster(selected[6:], "history_2.png")]
    provenance = {
        "source_csv": str(csv_path.relative_to(ROOT)), "source_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "historical_protocol": json.loads((BASE / "reports/protocol.json").read_text(encoding="utf-8")),
        "selection": "first minimum-ID non-cursive row per writer (Huaisu has only cursive); then next minimum ID for Huizong/Huaisu and first Huang Tingjian cursive row; fixed 11 IDs; no quality ranking",
        "display": "full 256px PNG displayed as RGB at 220px with Lanczos; borders outside tiles; no crop/registration/threshold/repair/inference/image hash",
        "weights": variants,
        "base20k": "200 archived predictions exist; original checkpoint not found in current workspace; images do not reconstruct weights",
        "base30k": "200 archived same historical-protocol predictions exist; local 30k checkpoint inspected but not rerendered this run",
        "comparison_boundary": "historical test200 only; separate from new final panels and from forthcoming same-grade 4090 evaluation",
        "samples": [{"img_id": r["img_id"], "writer": r["calligrapher"], "script": r["script"], "character": r["character"], "columns": [{"label": label, "path": str((BASE / "eval" / directory / f"{r['img_id']}.png").relative_to(ROOT))} for label, directory in COLUMNS]} for r in selected],
        "posters": posters,
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for info in posters:
        with Image.open(ROOT / info["path"]) as image:
            image.verify()
    print(json.dumps({"samples": len(selected), "posters": posters, "weights": len(variants)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
