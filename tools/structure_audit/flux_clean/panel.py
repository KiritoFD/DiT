"""Render labeled RAW/Flux/current-STD/alias-STD review panels."""
import csv
import argparse
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img-ids", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = Path("runs/pred_bias_1212")
    rows = list(csv.DictReader((root / "flux_clean/audit.csv").open(encoding="utf-8-sig")))
    ground = list(csv.DictReader(Path("data_audit/manifests/master.csv").open(encoding="utf-8-sig")))
    manifest = list(csv.DictReader((root / "raw_binary_v2/train_corrected.csv").open(encoding="utf-8-sig")))
    stdrows = csv.DictReader(Path("assets/top8_merged_v4_20261127/std_bbox64/index.csv").open(encoding="utf-8-sig"))
    std = {(x["script_id"], x["character"]): x["path"] for x in stdrows}
    ground_by_id = {x["img_id"]: x for x in ground}
    manifest_by_id = {x["img_id"]: x for x in manifest}
    assert len(ground_by_id) == len(ground) == len(manifest_by_id) == len(manifest)
    if args.img_ids:
        selected_img_ids = [line.strip() for line in args.img_ids.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        by_id = {record["img_id"]: record for record in rows}
        records = [by_id[img_id] for img_id in selected_img_ids]
    else:
        records = sorted((x for x in rows
                          if x["status"] == "review_consensus_candidate" and
                          min(float(x["flux_gain"]), float(x["raw_gain"])) >= .12 and
                          min(float(x["best_flux_score"]), float(x["best_raw_score"])) >= .60),
                         key=lambda x: min(float(x["flux_gain"]), float(x["raw_gain"])), reverse=True)[:40]
    out = args.out or root / "flux_clean/review"
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 12, index=2)
    glyphfont = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 15, index=2)
    captions = ["RAW original scan", "Flux cleaned", "Current STD", "Unverified nearest STD"]
    for batch_start in range(0, len(records), 10):
        batch = records[batch_start:batch_start+10]
        canvas = Image.new("RGB", (2*860, 5*240), "#e9eef2")
        draw = ImageDraw.Draw(canvas)
        for j, record in enumerate(batch):
            row_id = int(record["row_id"])
            original = ground_by_id[record["img_id"]]
            train = manifest_by_id[record["img_id"]]
            assert train["character"] == record["character"]
            x, y = (j%2)*860, (j//2)*240
            draw.text((x+8,y+2), f"row {row_id} img {train['img_id']} {train['slot_name']} label={train['character']} aliases={record['source_aliases']}", font=glyphfont, fill="#18324b")
            judgement=(f"仅异常筛查 {record['status']} RAW候选 {record['best_raw']} Flux候选 {record['best_flux']} "
                       f"增益 {float(record['raw_gain']):.2f}/{float(record['flux_gain']):.2f}，不可据此改标")
            draw.text((x+8,y+24), judgement[:95], font=glyphfont, fill="#9c4f25")
            current_path=Path("assets/top8_merged_v4_20261127/std_bbox64")/std[train['script_id'],train['character']]
            alt_char=(record['alias_candidate'] if record['status']=='review_simplified_traditional_variant'
                      else record['best_flux'])
            alt_path=Path("assets/top8_merged_v4_20261127/std_bbox64")/std[train['script_id'],alt_char]
            images=[cv2.imread(original['raw_scan_path']),cv2.imread(original['cleaned_path']),
                    cv2.imread(str(current_path),cv2.IMREAD_GRAYSCALE),cv2.imread(str(alt_path),cv2.IMREAD_GRAYSCALE)]
            for k,image in enumerate(images):
                x0=x+8+k*212
                if k >= 2: image=cv2.cvtColor(255-image,cv2.COLOR_GRAY2RGB)
                else: image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(image)
                if k >= 2:
                    pil = pil.resize((128,128))
                pil.thumbnail((204,145))
                canvas.paste(pil,(x0,y+49))
                label=captions[k] if k!=3 else (f"{alt_char} · unverified" if alt_char!=train['character'] else "same label")
                draw.text((x0,y+198),label,font=glyphfont,fill="#18324b")
            draw.text((x+8,y+218),f"STD score RAW/Flux {float(record['current_raw_score']):.2f}/{float(record['current_flux_score']):.2f} · candidate {float(record['best_raw_score']):.2f}/{float(record['best_flux_score']):.2f} · gain {float(record['raw_gain']):.2f}/{float(record['flux_gain']):.2f}",font=font,fill="#536b7c")
        canvas.save(out/f"panel_{batch_start//10+1:02}.png")
    print(json.dumps(dict(reviewed=len(records),panels=(len(records)+9)//10,output=str(out)),ensure_ascii=False))


if __name__ == "__main__": main()
