"""Binarize a scan without consulting its label or any other rendering."""
import cv2
import numpy as np

from tools.binary_clean.algorithm import normalize_polarity


def binarize(bgr, *, denoise=False):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray, meta = normalize_polarity(gray)
    b, g, r = cv2.split(bgr.astype(np.int16))
    red = (r - g > 55) & (r - b > 55) & (r > 130) & (g < 150)
    h, w = gray.shape
    # A mild low-pass before thresholding suppresses stone grain without filling counters.
    def segment(sigma):
        smooth = cv2.GaussianBlur(gray, (0, 0), sigma)
        return cv2.threshold(smooth, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

    sigma = max(.55, max(h, w) / 400)
    mask = segment(sigma)
    if meta["polarity_confidence"] < .2 and mask.mean() > .6:
        gray = 255 - gray
        meta["inverted"] = not meta["inverted"]
        mask = segment(sigma)
    # Brown ink on warm paper can satisfy the seal test over the entire character.
    stamp = 15 < red.sum() < gray.size / 4 and mask[red].sum() < mask.sum() * .5
    if stamp:
        gray[red] = np.percentile(gray[~red], 85)
        mask = segment(sigma)
    grain = cv2.connectedComponents(mask)[0] - 1 > 100
    if grain:
        mask = segment(max(1.1, max(h, w) / 260))
    if denoise:
        initial = mask.sum()
        if grain or cv2.connectedComponents(mask)[0] > 45:
            from tools.pred_bias.binary.denoise.filter import suppress
            mask = suppress(mask)
        meta["removed"] = float(1-mask.sum()/initial)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    x, y, width, height, area = stats.T
    largest = area[1:].max()
    edge = (x <= 1) | (y <= 1) | (x + width >= w - 1) | (y + height >= h - 1)
    long = (width > .55 * w) | (height > .55 * h)
    core = area >= max(1, round(largest * .009), round(mask.size * .0005) if grain else 0)
    core[0] = False
    # Keep detached points close to strokes. Never discard a long bar for touching the crop.
    nearby = cv2.dilate(core[labels].astype(np.uint8), np.ones((3, 3), np.uint8),
                        iterations=max(2, round(max(h, w) * .025)))
    close = np.bincount(labels.ravel(), nearby.ravel()) > 0
    tiny = max(3, round(gray.size * (.00025 if grain else .00008)))
    keep = core | (close & (area >= tiny)) | long
    keep &= ~(edge & ~long & (area < .12 * largest))
    keep[0] = False
    ink = keep[labels].astype(np.uint8)
    left, top, cw, ch = cv2.boundingRect(ink)
    crop = ink[top:top+ch, left:left+cw] * 255
    scale = 216 / max(cw, ch)
    nh, nw = max(1, round(ch * scale)), max(1, round(cw * scale))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    canvas = np.full((256, 256), 255, np.uint8)
    i, j = (256 - nh) // 2, (256 - nw) // 2
    canvas[i:i+nh, j:j+nw] = (resized < 128).astype(np.uint8) * 255
    meta.update(stamp=int(stamp), grain=int(grain), raw_ink=mask.mean(), retained=ink.sum()/mask.sum(),
                ink_ratio=(canvas == 0).mean(), components=int(keep.sum()))
    return canvas, meta
