"""Measure frozen SD-VAE effects on a predeclared binary-image subset."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    args = parser.parse_args()
    root = args.images.resolve()
    vae_path = Path("pretrained_models/sd-vae-ft-ema")
    with open(root / "train_corrected.csv", encoding="utf-8-sig", newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    slots = {"宋徽宗_楷", "欧阳询_楷", "颜真卿_楷", "米芾_行", "苏轼_行", "怀素_草"}
    candidates = [row for row in all_rows if row["slot_name"] in slots]
    by_slot = {}
    for slot in sorted(slots):
        pool = [row for row in candidates if row["slot_name"] == slot]
        by_slot[slot] = sorted(pool, key=lambda row: (abs(float(row["ink_ratio"]) - .12), int(row["img_id"])))
    selected = []
    for slot, pool in by_slot.items():
        selected.extend(pool[:3])
    vae = AutoencoderKL.from_pretrained(vae_path, torch_dtype=torch.float16, local_files_only=True)
    vae.eval().requires_grad_(False).to("cuda", memory_format=torch.channels_last)
    rows, tiles = [], []
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    for start in range(0, len(selected), 24):
        batch = selected[start:start+24]
        gray = np.stack([np.asarray(Image.open(r["image_path"]).convert("L"), dtype=np.uint8)
                         for r in batch])
        pixels = torch.from_numpy(gray).to("cuda", dtype=torch.float16).div_(127.5).sub_(1)
        x = pixels[:, None].expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        with torch.inference_mode():
            latent = vae.encode(x).latent_dist.mode()
            decoded = vae.decode(latent).sample.float().mean(1).cpu().numpy()
        reconstructed = np.clip(np.rint((decoded+1)*127.5), 0, 255).astype(np.uint8)
        for src, rec, row in zip(gray, reconstructed, batch, strict=True):
            src_fg = src < 128
            rec_fg = rec < 128
            intersection = int((src_fg & rec_fg).sum())
            f1 = 2*intersection/max(1, int(src_fg.sum()+rec_fg.sum()))
            rows.append(dict(img_id=row["img_id"], slot=row["slot_name"], character=row["character"],
                             raw_path=row["raw_scan_path"], image_path=row["image_path"],
                             threshold_f1=f1, ink_ratio_raw=float(src_fg.mean()),
                             ink_ratio_vae=float(rec_fg.mean()), mae=float(np.abs(src.astype(float)-rec).mean())))
            src_rgb=Image.fromarray(src).convert("RGB"); rec_rgb=Image.fromarray(rec).convert("RGB")
            original=Image.open(row["raw_scan_path"]).convert("RGB")
            original.thumbnail((118,118)); src_rgb.thumbnail((118,118)); rec_rgb.thumbnail((118,118))
            panel=Image.new("RGB",(390,150),"white")
            panel.paste(original,(3,24)); panel.paste(src_rgb,(132,24)); panel.paste(rec_rgb,(261,24))
            draw=ImageDraw.Draw(panel)
            draw.text((4,3),f"{row['img_id']} {row['slot_name']} {row['character']}",fill="#18324b",font=font)
            for x,label in ((8,"扫描"),(142,"V2"),(272,"VAE往返")):
                draw.text((x,127),label,fill="#18324b",font=font)
            tiles.append(panel)
    canvas=Image.new("RGB",(390*3,150*((len(tiles)+2)//3)),"#edf2f4")
    for i,tile in enumerate(tiles): canvas.paste(tile,((i%3)*390,(i//3)*150))
    args.output.mkdir(parents=True,exist_ok=True)
    canvas.save(args.output/"vae_roundtrip.jpg",quality=92)
    with (args.output/"vae_roundtrip.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={"count":len(rows),"selected_per_slot":{k:sum(r["slot"]==k for r in rows) for k in sorted(slots)},
             "threshold_f1_mean":float(np.mean([r["threshold_f1"] for r in rows])),
             "threshold_f1_p10":float(np.percentile([r["threshold_f1"] for r in rows],10)),
             "mae_mean":float(np.mean([r["mae"] for r in rows])),"vae":str(vae_path),
             "vae_path_rule":"Frozen VAE decode after posterior mode encode; threshold at 128",
             "is_generator_sample":False}
    (args.output/"vae_roundtrip.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=="__main__":main()
