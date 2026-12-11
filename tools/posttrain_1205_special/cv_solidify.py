"""Ancient CV ink-solidification pipeline: border-line cleanup, tiny-hole filling, directional closing, S-curve black stretch."""
import cv2
import numpy as np


def cv_solidify_calligraphy(
    img_gray_u8: np.ndarray,
    is_training_source: bool = False,
    max_hole_area: int = 18,
    line_len: int = 5,
    ink_center: float = 0.40,
    ink_slope: float = 10.0,
) -> np.ndarray:
    """
    Input: uint8 grayscale [0, 255] (white=255, ink=0).
    Output: uint8 grayscale [0, 255] (solid ink without pores, preserving thin strokes and parallel gaps).
    """
    ink = 1.0 - (img_gray_u8.astype(np.float32) / 255.0)

    if is_training_source:
        border_mask = np.zeros_like(ink, dtype=bool)
        border_mask[:4, :] = True
        border_mask[-4:, :] = True
        border_mask[:, :4] = True
        border_mask[:, -4:] = True
        band16 = np.zeros_like(ink, dtype=bool)
        band16[:16, :] = True
        band16[-16:, :] = True
        band16[:, :16] = True
        band16[:, -16:] = True
        bin_fg = (ink > 0.25).astype(np.uint8)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bin_fg, connectivity=8)
        for lbl in range(1, n_lbl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            comp_mask = labels == lbl
            in_inner4 = comp_mask[border_mask].sum() / max(area, 1) > 0.80
            in_band16_line = (
                comp_mask[band16].sum() / max(area, 1) > 0.90
                and min(bw, bh) <= 6
                and max(bw, bh) >= 48
            )
            if in_inner4 or in_band16_line:
                ink[comp_mask] = 0.0

    bg_bin = (ink <= 0.35).astype(np.uint8)
    n_bg, bg_lbl, bg_stats, _ = cv2.connectedComponentsWithStats(bg_bin, connectivity=4)
    h, w = ink.shape
    hole_mask = np.zeros((h, w), dtype=np.uint8)
    for lbl in range(1, n_bg):
        x, y, bw, bh, area = bg_stats[lbl]
        touches_border = (x == 0) or (y == 0) or (x + bw >= w) or (y + bh >= h)
        if (not touches_border) and (area <= max_hole_area):
            hole_mask[bg_lbl == lbl] = 1
    if hole_mask.any():
        local_ink = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        ink = np.where(hole_mask > 0, np.maximum(ink, local_ink), ink)

    mid = line_len // 2
    k0 = np.zeros((line_len, line_len), np.uint8)
    k0[mid, :] = 1
    k90 = np.zeros((line_len, line_len), np.uint8)
    k90[:, mid] = 1
    k45 = np.eye(line_len, dtype=np.uint8)
    k135 = np.fliplr(k45)
    closed_list = [cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k) for k in (k0, k90, k45, k135)]
    ink_closed = np.maximum(ink, np.max(np.stack(closed_list, axis=0), axis=0) * 0.85 + ink * 0.15)

    def _sig(x: np.ndarray | float) -> np.ndarray | float:
        return 1.0 / (1.0 + np.exp(-ink_slope * (x - ink_center)))

    s0, s1 = _sig(0.0), _sig(1.0)
    ink_solid = np.clip((_sig(ink_closed) - s0) / (s1 - s0), 0.0, 1.0)
    return np.clip((1.0 - ink_solid) * 255.0, 0, 255).astype(np.uint8)
