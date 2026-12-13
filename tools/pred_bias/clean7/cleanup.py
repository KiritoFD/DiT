"""Conservative cleanup of 256px black-on-white model outputs."""

import cv2
import numpy as np


def clean(gray, diameter=3):
    assert gray.shape == (256, 256) and gray.dtype == np.uint8
    ink = 255 - gray
    _, labels, stats, _ = cv2.connectedComponentsWithStats((ink >= 128).astype(np.uint8))
    x, y, w, h, area = stats.T
    # Detached ruler-like marks are common near the 20px training margin.
    edge = (x + w <= 28) | (y + h <= 28) | (x >= 228) | (y >= 228)
    rule = edge & (np.maximum(w, h) > 30) & (np.minimum(w, h) <= 3)
    # A clipped frame can be L-shaped. Require both straight legs to lie outside the body.
    for i in np.flatnonzero(((x <= 26) | (y <= 26)) & (w >= 64) & (h >= 12) & (area < 2.4 * (w + h))):
        patch = labels[y[i] : y[i] + h[i], x[i] : x[i] + w[i]] == i
        if patch[:4].any(0).mean() > 0.90 and patch[:, -4:].any(1).mean() > 0.80:
            rule[i] = True
    for i in np.flatnonzero(rule & (w >= 64) & (y <= 26)):
        rule |= (np.abs(x - (x[i] + w[i] - 1)) <= 5) & (w <= 3) & (y > y[i]) & (x > 170)
    drop = (area <= 6) | rule
    drop[0] = False
    remove = cv2.dilate(drop[labels].astype(np.uint8), np.ones((5, 5), np.uint8))
    ink[(remove > 0) & ((labels == 0) | drop[labels])] = 0
    if diameter:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)
    return 255 - ink
