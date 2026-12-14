"""Filter teacher trajectories to CFG2 groups with localized GT-supported wins."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def localized_roi(gt, low, high):
    error_low = np.abs(low.astype(np.int16) - gt.astype(np.int16)).astype(np.float32)
    error_high = np.abs(high.astype(np.int16) - gt.astype(np.int16)).astype(np.float32)
    gain = cv2.boxFilter(error_low - error_high, cv2.CV_32F, (9, 9), normalize=False)
    changed = np.abs(high.astype(np.int16) - low.astype(np.int16)) > 24
    raw = (gain > 255 * 3) & changed
    mask = cv2.dilate(raw.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    local = np.zeros_like(mask)
    for component in range(1, count):
        if stats[component, cv2.CC_STAT_AREA] <= 512:
            local |= labels == component
    return local, gain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="runs/stroke_repair/teacher_trajectories_raw")
    parser.add_argument("--output", default="runs/stroke_repair/teacher_trajectories")
    parser.add_argument("--minimum", type=int, default=1024)
    args = parser.parse_args()
    source, output = Path(args.input), Path(args.output)
    with np.load(source / "trajectories.npz") as data:
        arrays = {key: data[key] for key in data.files}
    n = len(arrays["group_img_ids"])
    with (source / "selection.csv").open(encoding="utf-8-sig", newline="") as stream:
        selection = list(csv.DictReader(stream))
    eligible, masks, gains = [], [], []
    for index in range(n):
        mask, gain = localized_roi(arrays["gt"][index], arrays["cfg1"][index], arrays["cfg2"][index])
        area = int(mask.sum())
        ink = int((arrays["gt"][index] < 128).sum())
        if 12 <= area <= min(int(mask.size * 0.08), int(ink * 0.2)):
            eligible.append(index)
            masks.append(mask)
            gains.append(float(gain[mask].mean()))
    print(f"localized CFG2 wins {len(eligible)}/{n}", flush=True)
    if len(eligible) < args.minimum:
        raise RuntimeError(f"Need at least {args.minimum} locally supported trajectory groups, got {len(eligible)}")
    output.mkdir(parents=True, exist_ok=True)
    z = np.concatenate([arrays["z"][step * n + eligible] for step in range(5)])
    v = np.concatenate([arrays["v"][step * n + eligible] for step in range(5)])
    t = np.concatenate([arrays["t"][step * n + eligible] for step in range(5)])
    ids = np.tile(arrays["group_img_ids"][eligible], 5)
    np.savez_compressed(output / "trajectories.npz", z=z, t=t, v=v, trajectory_img_ids=ids)
    selected = [selection[i] for i in eligible]
    with (output / "selection.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    quantiles = np.linspace(0, len(eligible) - 1, 16, dtype=int)
    order = np.argsort(gains)[::-1][quantiles]
    font_path = next(path for path in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                                       "C:/Windows/Fonts/msyh.ttc") if Path(path).is_file())
    font = ImageFont.truetype(font_path, 14)
    tile, row_height = 160, 178
    sheet = Image.new("RGB", (tile * 4, 22 + row_height * len(order)), "#eef1f3")
    draw = ImageDraw.Draw(sheet)
    for column, title in enumerate(("GT", "CFG1", "CFG2", "localized ROI")):
        draw.text((column * tile + 3, 2), title, font=font, fill="#172f46")
    for row_index, q in enumerate(order):
        group = eligible[q]
        mask = masks[q]
        y = 22 + row_index * row_height
        draw.text((3, y + 3), f"{selection[group]['character']} s{selection[group]['seed']} gain {gains[q]:.0f}",
                  font=font, fill="#172f46")
        overlay = np.stack([arrays["cfg1"][group]] * 3, axis=-1)
        overlay[mask] = (220, 55, 55)
        for column, image in enumerate((arrays["gt"][group], arrays["cfg1"][group],
                                        arrays["cfg2"][group], overlay)):
            sheet.paste(Image.fromarray(image).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS),
                        (column * tile, y))
    sheet.save(output / "teacher_review.png")
    (output / "contract.json").write_text(f'{{"groups":{len(eligible)},"states":{len(t)},"cfg_scale":2.0}}')


if __name__ == "__main__":
    main()
