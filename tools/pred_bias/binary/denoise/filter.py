"""Use locally dense stroke interiors to reject disconnected rubbing grain."""

import cv2
import numpy as np


def suppress(mask):
    side = max(mask.shape)
    _, cc, boxes, _ = cv2.connectedComponentsWithStats(mask)
    areas = boxes[1:, 4]
    debris = areas[areas < mask.size * 0.003].sum()
    if debris < mask.sum() * 0.035:
        return mask
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    radius = min(side * 0.023, dist.max() * 0.32)
    dense = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(0.9, radius * 0.75))
    seed = ((dist >= radius) & (dense > 0.72)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(seed)
    span = stats[:, 2:4].max(1)
    keep = (stats[:, 4] >= max(2, radius**2 * 0.6)) | (span > side * 0.042)
    keep[0] = False
    # Constrain regrowth to original ink so gaps and white channels stay open.
    support = keep[labels].astype(np.uint8)
    for _ in range(round(radius * 1.6)):
        support = cv2.dilate(support, None) & mask
    # Protect elongated components and isolated high-density dots.
    w, h, area = boxes[:, 2:].T
    solid = (area >= mask.size * 0.0007) & (area > 0.52 * w * h)
    solid[0] = False
    support |= solid[cc]
    return support if support.any() else mask
