"""Keep only localized CFG changes that improve neighborhood agreement to GT."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="runs/stroke_repair/cfg_pairs")
    parser.add_argument("--output", default="runs/stroke_repair/repair_v2_data")
    args = parser.parse_args()
    source, output = Path(args.input), Path(args.output)
    with np.load(source / "images.npz") as data:
        gt, low = data["gt"], data["cfg1"]
        high15, high2, roundtrip = data["cfg1.5"], data["cfg2"], data["vae_roundtrip"]
    cfg_inputs, cfg_targets, cfg_masks, scores = [], [], [], []
    vae_inputs, vae_targets, vae_masks = [], [], []
    kernel = (9, 9)
    for index in range(len(gt)):
        error_low = np.abs(low[index].astype(np.int16) - gt[index].astype(np.int16)).astype(np.float32)
        gains, changed = [], []
        for candidate in (high15[index], high2[index]):
            error = np.abs(candidate.astype(np.int16) - gt[index].astype(np.int16)).astype(np.float32)
            gain = cv2.boxFilter(error_low - error, cv2.CV_32F, kernel, normalize=False)
            gains.append(gain)
            changed.append(np.abs(candidate.astype(np.int16) - low[index].astype(np.int16)) > 24)
        best = np.maximum(gains[0], gains[1])
        source_choice = gains[1] > gains[0]
        reliable = (best > 255 * 3) & (changed[0] | changed[1])
        mask = cv2.dilate(reliable.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        local = np.zeros_like(mask)
        for component in range(1, component_count):
            if stats[component, cv2.CC_STAT_AREA] <= 512:
                local |= labels == component
        mask = local
        count = int(mask.sum())
        ink_pixels = int((gt[index] < 128).sum())
        if 12 <= count <= min(int(gt[index].size * 0.08), int(ink_pixels * 0.2)):
            target = low[index].copy()
            target[mask & ~source_choice] = high15[index][mask & ~source_choice]
            target[mask & source_choice] = high2[index][mask & source_choice]
            cfg_inputs.append(low[index])
            cfg_targets.append(target)
            cfg_masks.append(mask.astype(np.uint8))
            scores.append(dict(index=index, pixels=count, mean_local_gain=float(best[mask].mean())))
        difference = np.abs(roundtrip[index].astype(np.int16) - gt[index].astype(np.int16)) > 16
        mask_vae = cv2.dilate(difference.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if mask_vae.any():
            vae_inputs.append(roundtrip[index])
            vae_targets.append(gt[index])
            vae_masks.append(mask_vae.astype(np.uint8))
    if not cfg_inputs:
        raise RuntimeError("No locally beneficial CFG pairs survived the registered filter")
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "cfg_pairs.npz", input=np.stack(cfg_inputs), target=np.stack(cfg_targets),
                        defect=np.stack(cfg_masks), indices=np.array([r["index"] for r in scores]))
    np.savez_compressed(output / "vae_pairs.npz", input=np.stack(vae_inputs), target=np.stack(vae_targets),
                        defect=np.stack(vae_masks))
    with (output / "cfg_selection.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("index", "pixels", "mean_local_gain"))
        writer.writeheader()
        writer.writerows(scores)
    by_gain = np.argsort([-x["mean_local_gain"] for x in scores])
    order = by_gain[np.linspace(0, len(by_gain) - 1, 16, dtype=int)]
    tile, label_height = 160, 20
    font_path = next(path for path in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                                       "C:/Windows/Fonts/msyh.ttc") if Path(path).is_file())
    font = ImageFont.truetype(font_path, 15)
    sheet = Image.new("RGB", (tile * 4, 24 + len(order) * (tile + label_height)), "#eef1f3")
    draw = ImageDraw.Draw(sheet)
    for col, title in enumerate(("GT", "CFG1", "local best CFG target", "supervised defect ROI")):
        draw.text((col * tile + 3, 3), title, font=font, fill="#172f46")
    npz = np.load(source / "images.npz")
    manifest = list(csv.DictReader((source / "selection.csv").open(encoding="utf-8-sig", newline="")))
    for row_index, selected_index in enumerate(order):
        score = scores[int(selected_index)]
        index = score["index"]
        y = 24 + row_index * (tile + label_height)
        seed_row = manifest[index]
        draw.text((4, y + 2), f"{seed_row['character']} s{seed_row['seed']} gain {score['mean_local_gain']:.0f}",
                  font=font, fill="#172f46")
        mask = cfg_masks[int(selected_index)].astype(bool)
        overlay = np.stack([low[index]] * 3, axis=-1)
        overlay[mask] = (220, 55, 55)
        for col, image in enumerate((npz["gt"][index], low[index], cfg_targets[int(selected_index)], overlay)):
            image = Image.fromarray(image).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
            sheet.paste(image, (col * tile, y))
    sheet.save(output / "cfg_local_review.png")
    print(f"CFG candidates {len(scores)}/{len(gt)}; VAE pairs {len(vae_inputs)}/{len(gt)}; output {output}")


if __name__ == "__main__":
    main()
