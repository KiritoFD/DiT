"""Build a fixed-index contact sheet from existing remote eval PNGs."""

import csv
import hashlib
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[4]
OUTPUT = ROOT / "docs/method/figures/huizong/area_vs_raw_topology_115k_same_index.png"
PROVENANCE = OUTPUT.with_suffix(".json")
HOST = "4090"
BASE = "/root/Workspace/DiT/assets/flux-full/runs"
EVAL_CSV = ROOT / "docs/125/assets/clean57k_eval/eval_pair110.csv"
IDX = tuple(range(95, 104))
LABELS = (
    "GT", "pair110@110k", "raw-topology mix50@115k",
    "area-match mix50@115k", "area-match + VAE9k",
)
RUNS = {
    "GT": ("S4_top8_flux_full_posttrain_1205_std_envelope_pair", "gpu_eval_110000", "gt"),
    "pair110@110k": ("S4_top8_flux_full_posttrain_1205_std_envelope_pair", "gpu_eval_110000", "g"),
    "raw-topology mix50@115k": ("S4_top8_flux_full_posttrain_1206_hz_qwen_topology_mix50", "gpu_eval_115000", "g"),
    "area-match mix50@115k": ("S4_top8_flux_full_posttrain_1206_hz_qwen_area_matched_mix50", "gpu_eval_115000", "g"),
    "area-match + VAE9k": ("S4_top8_flux_full_posttrain_1206_hz_qwen_area_matched_mix50", "gpu_eval_115000_vae9k", "g"),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    eval_rows = {int(row["idx"]): row for row in csv.DictReader(EVAL_CSV.open(encoding="utf-8-sig", newline=""))}
    tmp = ROOT / "tmp/latest_poster"
    tmp.mkdir(parents=True, exist_ok=True)
    images, provenance = {}, {"source_eval_csv": EVAL_CSV.relative_to(ROOT).as_posix(), "source_eval_csv_sha256": sha256(EVAL_CSV), "rows": []}
    for idx in IDX:
        row = eval_rows[idx]
        record = {"idx": idx, "img_id": row["img_id"], "character": row["char"], "calligrapher": row["calligrapher"], "script": row["script"], "images": {}}
        for label in LABELS:
            run, folder, prefix = RUNS[label]
            if folder == "gpu_eval_112500": step = "0112500"
            elif folder == "gpu_eval_115000" or folder == "gpu_eval_115000_vae9k": step = "0115000"
            else: step = "0110000"
            path = f"{BASE}/{run}/{folder}/eval_samples_ctrl/step{step}/eval200fix/{prefix}{idx}.png"
            if folder == "gpu_eval_115000_vae9k":
                path = f"{BASE}/{run}/{folder}/eval_samples_ctrl/step0115000/eval200fix/{prefix}{idx}.png"
            if label in ("GT", "pair110@110k"):
                path = f"{BASE}/{run}/{folder}/eval_samples_ctrl/step0110000/eval200fix/{prefix}{idx}.png"
            dest = tmp / f"{idx}_{LABELS.index(label)}.png"
            result = subprocess.run(["scp", "-q", f"{HOST}:{path}", str(dest)], capture_output=True, timeout=25)
            if result.returncode:
                raise RuntimeError(result.stderr.decode(errors="replace"))
            image = Image.open(dest).convert("RGB")
            if image.size != (256, 256):
                raise ValueError(f"unexpected image size: {path} {image.size}")
            images[(idx, label)] = dest
            record["images"][label] = {"remote_path": path, "sha256": sha256(dest), "bytes": dest.stat().st_size}
        provenance["rows"].append(record)
    width_cell, row_height, header = 256, 286, 122
    canvas = Image.new("RGB", (width_cell * len(LABELS), header + row_height * len(IDX)), "white")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype("msyh.ttc", 22)
    small = ImageFont.truetype("msyh.ttc", 15)
    tiny = ImageFont.truetype("msyh.ttc", 12)
    draw.text((8, 6), "宋徽宗楷：同一评测字下的目标处理与mix50结果", font=title, fill="#111827")
    draw.text((8, 38), "共享eval200fix索引与256×256画布；未对单字裁切、配准、阈值化或改笔画。", font=small, fill="#374151")
    draw.text((8, 65), "raw topology与binary area-matched是两份不同训练目标/latent；poster只作固定panel诊断。", font=tiny, fill="#4b5563")
    for col, label in enumerate(LABELS):
        draw.text((col * width_cell + 4, 91), label, font=tiny, fill="#111827")
    for row_num, idx in enumerate(IDX):
        y = header + row_num * row_height
        record = provenance["rows"][row_num]
        draw.text((4, y), f"{record['character']} · idx={idx} · img_id={record['img_id']}", font=tiny, fill="#111827")
        for col, label in enumerate(LABELS):
            canvas.paste(Image.open(images[(idx, label)]).convert("RGB"), (col * width_cell, y + 22))
        draw.line((0, y + row_height - 3, width_cell * len(LABELS), y + row_height - 3), fill="#d1d5db")
    canvas.save(OUTPUT, optimize=True)
    provenance["poster"] = {"path": OUTPUT.relative_to(ROOT).as_posix(), "sha256": sha256(OUTPUT), "bytes": OUTPUT.stat().st_size}
    PROVENANCE.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT.relative_to(ROOT), OUTPUT.stat().st_size)


if __name__ == "__main__":
    main()
