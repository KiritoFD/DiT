"""Render matched sharp-arm posters from completed eval200 directories."""
import argparse
import csv
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.posttrain_1203.report.poster import rows_from, select_panel
from PIL import Image, ImageChops, ImageDraw, ImageFont

BASE = ROOT / "assets/flux-full"
OUT = BASE / "posttrain_1206/posters"
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def eval_dir(run_name, step, suffix=""):
    return BASE / "runs" / f"S4_top8_flux_full_posttrain_1206_{run_name}" / f"gpu_eval_{step}{suffix}"


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {int(row["img_id"]): row for row in csv.DictReader(stream)}


def load_image(path):
    with Image.open(path) as image:
        if image.size != (256, 256):
            raise ValueError(f"Expected 256x256 PNG: {path} {image.size}")
        return image.convert("RGB")


def column(label, directory, step):
    manifest = directory / "eval_stdskel_batch.csv"
    complete = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
    if complete["identity"]["step"] != step:
        raise ValueError(f"Step mismatch: {directory}")
    return dict(label=label, directory=directory / "eval_samples_ctrl" / f"step{step:07d}" / "eval200fix",
                step=step, rows=load_csv(manifest))


def training_support(path, characters):
    exact = Counter()
    other = Counter()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            char = row["character"]
            if char not in characters:
                continue
            if row["calligrapher"] == "宋徽宗" and row["script"] == "楷":
                exact[char] += 1
            else:
                other[char] += 1
    return {char: (exact[char], other[char]) for char in characters}


def render(filename, title, subtitle, selected, columns, cell=190, support=None):
    labels = ["GT"] + [c["label"] for c in columns]
    margin, label_w, gap = 24, 235, 10
    header_h, row_h, footer_h = 145, 238, 65
    width = margin * 2 + label_w + len(labels) * (cell + gap) - gap
    height = header_h + len(selected) * row_h + footer_h
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(str(FONT), 29)
    body_font = ImageFont.truetype(str(FONT), 20)
    small_font = ImageFont.truetype(str(FONT), 15)
    draw.text((margin, 18), title, font=title_font, fill="#152238")
    draw.text((margin, 60), subtitle, font=body_font, fill="#536175")
    draw.text((margin, 95), "格下：SSIM / Ink-IoU / Frag；固定噪声、EMA、Heun50、CFG1。", font=small_font, fill="#65748b")
    x = margin + label_w
    for label in labels:
        draw.text((x + (cell - draw.textlength(label, font=body_font)) / 2, 118), label, font=body_font, fill="#152238")
        x += cell + gap

    source_rows = columns[0]["rows"]
    provenance = []
    for row_i, idx in enumerate(selected):
        row = next(r for r in source_rows.values() if int(r["idx"]) == idx)
        y = header_h + row_i * row_h
        label = f"{row['calligrapher']} · {row['script']} · {row['char']}\nidx={idx}  img={row['img_id']}"
        draw.multiline_text((margin, y + 30), label, font=body_font, fill="#152238", spacing=7)
        record = {"idx": idx, "img_id": row["img_id"], "calligrapher": row["calligrapher"],
                  "script": row["script"], "character": row["char"]}
        if support is not None:
            exact, other = support[row["char"]]
            status = "seen" if exact else "unseen"
            draw.multiline_text((margin, y + 125), f"{status} · 本槽={exact}\n同字其他槽={other}",
                                font=small_font, fill="#1b6b3a" if exact else "#a02020", spacing=4)
            record.update(training_status=status, exact_slot_count=exact, other_slot_same_char_count=other)
        gt_path = columns[0]["directory"] / f"gt{idx}.png"
        gt = load_image(gt_path)
        x = margin + label_w
        canvas.paste(gt.resize((cell, cell), Image.LANCZOS), (x, y + 8))
        draw.text((x + 60, y + 202), "GT", font=small_font, fill="#555555")
        x += cell + gap
        images = {"GT": str(gt_path)}
        for c in columns:
            path = c["directory"] / f"g{idx}.png"
            image = load_image(path)
            if ImageChops.difference(gt, load_image(c["directory"] / f"gt{idx}.png")).getbbox():
                raise ValueError(f"GT mismatch at idx={idx}: {c['label']}")
            canvas.paste(image.resize((cell, cell), Image.LANCZOS), (x, y + 8))
            rec = c["rows"][int(row["img_id"])]
            caption = f"{float(rec['ssim']):.3f} / {float(rec['ink_iou']):.3f} / {float(rec['frag_ratio']):.2f}"
            draw.text((x + 12, y + 202), caption, font=small_font, fill="#555555")
            images[c["label"]] = str(path)
            x += cell + gap
        provenance.append({**record, "images": images})
    draw.text((margin, height - 42), "Display resize only; no crop, alignment, thresholding or stroke correction. eval200 is reused diagnostic data.",
              font=small_font, fill="#65748b")
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / filename
    canvas.save(output)
    output.with_suffix(".json").write_text(json.dumps({"title": title, "n": len(selected), "samples": provenance},
                                                       ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def render_train(filename, title, subtitle, manifest_path):
    with zipfile.ZipFile(manifest_path) as archive:
        manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        columns = [("原图 Source", "source"), ("早期 Klein", "early_klein"),
                   ("当前训练目标", "target"), ("恢复候选 v2", "restored_v2")]
        cell, label_w, gap, margin = 224, 235, 10, 24
        header_h, row_h, footer_h = 145, 238, 65
        width = margin * 2 + label_w + len(columns) * (cell + gap) - gap
        height = header_h + len(manifest) * row_h + footer_h
        canvas = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(canvas)
        title_font = ImageFont.truetype(str(FONT), 29)
        body_font = ImageFont.truetype(str(FONT), 20)
        small_font = ImageFont.truetype(str(FONT), 15)
        draw.text((margin, 18), title, font=title_font, fill="#152238")
        draw.text((margin, 60), subtitle, font=body_font, fill="#536175")
        draw.text((margin, 95), "训练 GT 不是模型生成；v2 恢复候选尚未验收。只做显示缩放。", font=small_font, fill="#65748b")
        x = margin + label_w
        for label, _ in columns:
            draw.text((x + (cell - draw.textlength(label, font=body_font)) / 2, 118), label, font=body_font, fill="#152238")
            x += cell + gap
        provenance = []
        for row_i, row in enumerate(manifest):
            y = header_h + row_i * row_h
            iid = str(row["img_id"])
            label = f"{row['calligrapher']} · {row['script']} · {row['character']}\nid={iid}\ncohort={row['cohort']}"
            draw.multiline_text((margin, y + 30), label, font=body_font, fill="#152238", spacing=7)
            draw.text((margin, y + 150), "seen · 训练集=1", font=small_font, fill="#1b6b3a")
            x = margin + label_w
            images = {}
            for column_label, folder in columns:
                name = f"{folder}/{iid}.png"
                with Image.open(io.BytesIO(archive.read(name))) as image:
                    tile = image.convert("RGB").resize((cell, cell), Image.LANCZOS)
                canvas.paste(tile, (x, y + 8))
                images[column_label] = f"{manifest_path}:{name}"
                x += cell + gap
            provenance.append({"img_id": row["img_id"], "character": row["character"],
                               "calligrapher": row["calligrapher"], "script": row["script"],
                               "cohort": row["cohort"], "training_status": "seen", "exact_slot_count": 1,
                               "images": images})
        draw.text((margin, height - 42), "Source: docs/125/assets/huizong_train_panel.zip; no crop, alignment, thresholding or stroke correction.",
                  font=small_font, fill="#65748b")
        OUT.mkdir(parents=True, exist_ok=True)
        output = OUT / filename
        canvas.save(output)
        output.with_suffix(".json").write_text(json.dumps({"title": title, "n": len(manifest), "samples": provenance},
                                                           ensure_ascii=False, indent=2), encoding="utf-8")
        return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true", help="Render the available FFT 112.5k/115k comparison only")
    args = parser.parse_args()

    pair110 = column("pair110", BASE / "runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/gpu_eval_110000", 110000)
    all_rows = rows_from(BASE / "runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/gpu_eval_110000/eval_stdskel_batch.csv")
    common = [r["idx"] for r in select_panel(all_rows)]
    if args.partial:
        freq112 = column("FFT 112.5k", eval_dir("freq_sharp_pair110", 112500), 112500)
        freq115 = column("FFT 115k", eval_dir("freq_sharp_pair110", 115000), 115000)
        huizong_rows = [r for r in all_rows.values() if r["calligrapher"] == "宋徽宗" and r["script"] == "楷"]
        huizong = sorted(r["idx"] for r in huizong_rows)
        support = training_support(ROOT / "assets/flux-full/train_weighted_50k.csv",
                                   {r["character"] for r in huizong_rows})
        outputs = [
            render(
                "sharp_partial_common_20.png",
                "Sharp 4-arm partial · fixed 20-character panel",
                "pair110 vs FFT sharp at 112.5k / 115k; Pixel and LPIPS arms not evaluated",
                common, [pair110, freq112, freq115], cell=224,
            ),
            render(
                "sharp_partial_huizong_kai9.png",
                "Sharp 4-arm partial · 宋徽宗楷书 9 例",
                "pair110 vs FFT sharp at 112.5k / 115k; fixed 9 Kai samples",
                huizong, [pair110, freq112, freq115], cell=224, support=support,
            ),
            render_train(
                "sharp_partial_huizong_train9.png",
                "Sharp 4-arm partial · 宋徽宗训练集 9 例",
                "原图 / 早期 Klein / 当前 full-clean 训练目标 / 恢复候选 v2",
                ROOT / "docs/125/assets/huizong_train_panel.zip",
            ),
        ]
        for output in outputs:
            print(output)
        return

    freq = column("FFT 115k", eval_dir("freq_sharp_pair110", 115000), 115000)
    pixel = column("Pixel 115k", eval_dir("pixel_sharp_complete", 115000), 115000)
    lpips = column("LPIPS 115k", eval_dir("lpips_aesthetic_struct", 115000), 115000)
    parent50 = column("50k base", BASE / "runs/S4_top8_flux_full/gpu_eval_50000", 50000)
    from50 = column("50k→55k", eval_dir("from50k_freq_sharp", 55000), 55000)
    from60 = column("50k→60k", eval_dir("from50k_freq_sharp", 60000), 60000)

    freq_vae = column("FFT + VAE9k", eval_dir("freq_sharp_pair110", 115000, "_vae9k"), 115000)
    pixel_vae = column("Pixel + VAE9k", eval_dir("pixel_sharp_complete", 115000, "_vae9k"), 115000)
    lpips_vae = column("LPIPS + VAE9k", eval_dir("lpips_aesthetic_struct", 115000, "_vae9k"), 115000)
    from60_vae = column("60k + VAE9k", eval_dir("from50k_freq_sharp", 60000, "_vae9k"), 60000)

    huizong = sorted(r["idx"] for r in all_rows.values() if r["calligrapher"] == "宋徽宗" and r["script"] == "楷")
    huaisu_all = sorted(r["idx"] for r in all_rows.values() if r["calligrapher"] == "怀素" and r["script"] == "草")
    huaisu = [huaisu_all[i] for i in np_linspace(0, len(huaisu_all) - 1, 12)]

    outputs = [
        render("sharp_common_20.png", "Sharp 4-arm · common 20", "pair110 vs FFT / Pixel / LPIPS at 115k", common, [pair110, freq, pixel, lpips]),
        render("sharp_huizong_kai_9.png", "Sharp 4-arm · Huizong Kai 9", "pair110 vs FFT / Pixel / LPIPS at 115k", huizong, [pair110, freq, pixel, lpips]),
        render("sharp_huaisu_12.png", "Sharp 4-arm · Huaisu cursive 12", "pair110 vs FFT / Pixel / LPIPS at 115k", huaisu, [pair110, freq, pixel, lpips]),
        render("sharp_from50k.png", "FFT from 50k · 55k / 60k", "Same FFT objective, original full 124486 data", common, [parent50, from50, from60]),
        render("sharp_cross_vae_common_20.png", "Cross-VAE · common 20", "Original VAE vs latest published decoder polish VAE9k", common,
               [pair110, freq, freq_vae, pixel, pixel_vae, lpips, lpips_vae], cell=165),
        render("sharp_from50k_cross_vae.png", "From-50k cross-VAE · common 20", "Original VAE vs latest published decoder polish VAE9k", common,
               [parent50, from60, from60_vae], cell=190),
    ]
    for output in outputs:
        print(output)


def np_linspace(start, stop, count):
    # Avoid a numpy dependency in this renderer.
    return [round(start + (stop - start) * i / (count - 1)) for i in range(count)]


if __name__ == "__main__":
    main()
