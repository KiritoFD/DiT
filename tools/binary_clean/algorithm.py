"""Conservative, label-free calligraphy binarization. CPU/OpenCV only."""
import cv2
import numpy as np


def _border(a, width):
    return np.concatenate([a[:width].ravel(), a[-width:].ravel(),
                           a[width:-width, :width].ravel(), a[width:-width, -width:].ravel()])


def normalize_polarity(gray):
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    threshold, mask = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = _border(mask, max(1, round(min(gray.shape) * .035)))
    bright_background = float(np.mean(border > 0))
    inverted = bright_background < .5
    normalized = 255 - gray if inverted else gray
    return normalized, dict(inverted=inverted, polarity_confidence=abs(bright_background - .5) * 2,
                           original_otsu_threshold=float(threshold))


def _prune(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'), 8)
    if count <= 1:
        return mask, 0
    areas = stats[:, cv2.CC_STAT_AREA]
    ink_area = int(mask.sum())
    largest = int(areas[1:].max())
    tiny = max(3, round(mask.size * .00006), round(largest * .002))
    anchor_area = max(tiny * 3, round(largest * .012))
    anchors = (areas >= anchor_area)
    anchors[0] = False
    # Retain multiple disconnected strokes and dots; never keep only the largest CC.
    anchor_mask = anchors[labels]
    distance = cv2.distanceTransform((~anchor_mask).astype('uint8'), cv2.DIST_L2, 3)
    stroke_distance = cv2.distanceTransform(mask.astype('uint8'), cv2.DIST_L2, 3)
    width = max(2., float(np.median(stroke_distance[mask])) * 2)
    keep = np.ones(count, dtype=bool)
    keep[0] = False
    nearest = np.full(count, np.inf)
    np.minimum.at(nearest, labels.ravel(), distance.ravel())
    keep[areas < tiny] = False
    keep[(areas < anchor_area) & (nearest > max(5, width * .8))] = False
    clean = keep[labels]
    return clean, int(mask.sum() - clean.sum())


def clean(rgb, size=512):
    original = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = original.shape
    scale = min(2., 512 / max(height, width))
    # Work near the source resolution; avoid magnifying tiny compression artifacts 10x.
    if scale != 1:
        gray = cv2.resize(original, (max(8, round(width * scale)), max(8, round(height * scale))), interpolation=cv2.INTER_CUBIC)
    else:
        gray = original.copy()
    gray, meta = normalize_polarity(gray)
    smooth = cv2.bilateralFilter(gray, 5, 22, 3)
    first_t, first = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    background = smooth[first == 0]
    spread = float(np.percentile(background, 95) - np.percentile(background, 5)) if background.size else 0.
    corrected = smooth
    if spread > 18:
        dist = cv2.distanceTransform((first > 0).astype('uint8'), cv2.DIST_L2, 3)
        stroke = float(np.percentile(dist[first > 0], 80)) * 2 if first.any() else 4.
        kernel_size = int(np.clip(round(stroke * 3), 21, 101)) | 1
        field = cv2.morphologyEx(smooth, cv2.MORPH_CLOSE, np.ones((kernel_size, kernel_size), np.uint8))
        field = cv2.GaussianBlur(field, (0, 0), max(2, kernel_size / 8))
        corrected = cv2.divide(smooth, np.maximum(field, 1), scale=255)
    threshold, binary = cv2.threshold(corrected, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = binary > 0
    ink, removed = _prune(ink)
    # Close only sub-pixel/small weathering gaps; large missing strokes are not invented.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(ink.astype('uint8'), cv2.MORPH_CLOSE, kernel) > 0
    count, holes, stats, _ = cv2.connectedComponentsWithStats((~closed).astype('uint8'), 8)
    fill = np.zeros(count, dtype=bool)
    max_hole = max(2, round(closed.size * .0001))
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area <= max_hole and x > 0 and y > 0 and x + w < closed.shape[1] and y + h < closed.shape[0]:
            fill[i] = True
    closed |= fill[holes]
    added = int(np.sum(closed & ~ink))
    strict = np.where(closed, 0, 255).astype('uint8')
    # Keep original framing/aspect. Padding and scaling do not move strokes relative to each other.
    ratio = min((size - 32) / strict.shape[1], (size - 32) / strict.shape[0])
    out_w, out_h = max(1, round(strict.shape[1] * ratio)), max(1, round(strict.shape[0] * ratio))
    scaled = cv2.resize(strict, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    strict_scaled = np.where(scaled < 128, 0, 255).astype('uint8')
    result = np.full((size, size), 255, np.uint8)
    soft = result.copy()
    x, y = (size - out_w) // 2, (size - out_h) // 2
    result[y:y+out_h, x:x+out_w] = strict_scaled
    soft[y:y+out_h, x:x+out_w] = scaled
    # Basic polarity-normalized Otsu baseline uses exactly the same framing.
    baseline = np.full((size, size), 255, np.uint8)
    base = cv2.resize(255-first, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    baseline[y:y+out_h, x:x+out_w] = base
    meta.update(removed_noise_pixels=removed, added_small_gap_pixels=added, background_spread=spread,
                local_background_corrected=spread > 18, final_otsu=float(threshold),
                ink_fraction=float(closed.mean()), needs_review=meta['polarity_confidence'] < .2 or not .003 < closed.mean() < .7)
    return result, soft, baseline, meta
