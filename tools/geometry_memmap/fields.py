"""Geometry extraction for the Sprint 1 field cache.

The extractor is deliberately deterministic and CPU-only.  The returned fields
are float32 in the documented ranges before the caller quantizes them to int8.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    label,
)
from skimage.morphology import skeletonize

CHANNEL_NAMES = ("I", "S", "U_tilde", "V_tilde", "D")
ATTR_NAMES = (
    "g_ink_ratio", "g_bbox_width", "g_bbox_height", "g_bbox_aspect",
    "g_centroid_x", "g_centroid_y", "g_bbox_fill", "g_bbox_area",
    "t_u_mean", "t_v_mean", "t_u_std", "t_v_std",
    "t_coherence_mean", "t_coherence_std", "t_skeleton_density",
    "t_direction_concentration",
    "b_stroke_width_mean", "b_stroke_width_std", "b_stroke_width_max",
    "b_skeleton_length", "b_endpoint_count", "b_junction_count",
    "b_component_count", "b_curvature_proxy",
)

_NEIGHBOR_RING = ((-1, 0), (-1, 1), (0, 1), (1, 1),
                  (1, 0), (1, -1), (0, -1), (-1, -1))


def load_gray(path: str, size: int, invert: bool = False) -> np.ndarray:
    """Load grayscale as float32, with inversion controlled by manifest provenance."""
    array = load_gray_raw(path, size)
    return 1.0 - array if invert else array


def load_gray_raw(path: str, size: int) -> np.ndarray:
    """Load grayscale without polarity normalization for manifest provenance."""
    with Image.open(path) as image:
        gray = image.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.float32) / 255.0


def _ink_geometry(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, str]:
    ink = gray < 0.5
    ratio = float(ink.mean())
    if ratio <= 1e-4:
        return ink, np.zeros_like(gray, dtype=bool), ratio, "empty"
    if ratio >= 0.55:
        return ink, np.zeros_like(gray, dtype=bool), ratio, "ambiguous_polarity_or_solid"
    border = np.concatenate((gray[0], gray[-1], gray[1:-1, 0], gray[1:-1, -1]))
    if float((border < 0.5).mean()) > 0.5:
        return ink, np.zeros_like(gray, dtype=bool), ratio, "dark_border_polarity"
    skel = skeletonize(ink)
    if not bool(skel.any()):
        return ink, skel, ratio, "empty_skeleton"
    return ink, skel, ratio, ""


def build_fields(gray: np.ndarray) -> tuple[np.ndarray, str, float]:
    """Return [5,H,W] float32 fields, reject reason, and ink ratio."""
    ink, skel, ink_ratio, reason = _ink_geometry(gray)
    if reason:
        return np.zeros((5, *gray.shape), dtype=np.float32), reason, ink_ratio

    smoothed = gaussian_filter(ink.astype(np.float32), sigma=1.0)
    # x points right and y points down; np.gradient yields row/y then col/x.
    gy, gx = np.gradient(smoothed)
    jxx = gaussian_filter(gx * gx, sigma=1.5)
    jyy = gaussian_filter(gy * gy, sigma=1.5)
    jxy = gaussian_filter(gx * gy, sigma=1.5)
    denom = jxx + jyy + 1e-6
    coherence = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2) / denom
    structure_norm = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2) + 1e-6
    # The dominant structure-tensor axis is the stroke normal, so rotate it
    # by 90 degrees to get the tangent double-angle field.
    cos2 = (jyy - jxx) / structure_norm
    sin2 = -2.0 * jxy / structure_norm

    hard_skel = skel.astype(np.float32)
    soft_skel = gaussian_filter(hard_skel, sigma=1.0)
    soft_skel /= float(soft_skel.max())
    ink_field = np.clip(1.0 - gray, 0.0, 1.0)
    u_tilde = np.clip(soft_skel * coherence * cos2, -1.0, 1.0)
    v_tilde = np.clip(soft_skel * coherence * sin2, -1.0, 1.0)
    signed_distance = distance_transform_edt(~ink) - distance_transform_edt(ink)
    signed_distance = np.clip(signed_distance / float(gray.shape[0]), -1.0, 1.0)
    fields = np.stack((ink_field, hard_skel, u_tilde, v_tilde, signed_distance), axis=0)
    return fields.astype(np.float32, copy=False), "", ink_ratio


def fields_to_attrs(fields: np.ndarray) -> np.ndarray:
    """Compute the fixed 24-dimensional G/T/B attribute vector."""
    ink, skeleton_field, u, v, signed_distance = fields
    mask = ink > 0.5
    if not bool(mask.any()):
        return np.full(len(ATTR_NAMES), np.nan, dtype=np.float32)
    ys, xs = np.where(mask)
    h, w = mask.shape
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    weights = ink.astype(np.float64)
    total = float(weights.sum())
    cx = float((weights * np.arange(w)[None, :]).sum() / total / max(w - 1, 1))
    cy = float((weights * np.arange(h)[:, None]).sum() / total / max(h - 1, 1))

    skeleton = skeleton_field > 0.5
    endpoint_count, junction_count = _skeleton_topology(skeleton)
    inside_distance = np.maximum(-signed_distance, 0.0)
    widths = 2.0 * inside_distance[skeleton] * h
    if widths.size == 0:
        widths = np.zeros(1, dtype=np.float32)
    component_count = int(label(skeleton)[1])
    u_weight = u * skeleton_field
    v_weight = v * skeleton_field
    direction_concentration = float(np.hypot(u_weight.mean(), v_weight.mean()))
    curvature = float(np.abs(np.gradient(np.gradient(skeleton_field, axis=0), axis=0)).mean()
                      + np.abs(np.gradient(np.gradient(skeleton_field, axis=1), axis=1)).mean())

    values = (
        float(mask.mean()), bw / w, bh / h, bw / bh,
        cx, cy, float(mask.sum() / (bw * bh)), float((bw * bh) / (w * h)),
        float(u_weight.mean()), float(v_weight.mean()), float(u_weight.std()), float(v_weight.std()),
        float(np.abs(u_weight).mean() + np.abs(v_weight).mean()),
        float(np.hypot(u_weight, v_weight).std()), float(skeleton.mean()), direction_concentration,
        float(widths.mean()), float(widths.std()), float(widths.max()), float(skeleton.sum()),
        float(endpoint_count), float(junction_count), float(component_count), curvature,
    )
    return np.asarray(values, dtype=np.float32)


def _skeleton_topology(skeleton: np.ndarray) -> tuple[int, int]:
    """Count 8-neighbor crossing-number endpoints and clustered junctions.

    Diagonal neighbors do not add a second edge when either orthogonal pixel is
    already occupied. This prevents a diagonal line from looking like a branch.
    """
    padded = np.pad(skeleton.astype(np.uint8), 1)
    endpoints = np.zeros(skeleton.shape, dtype=bool)
    branches = np.zeros(skeleton.shape, dtype=bool)
    for y, x in zip(*np.nonzero(skeleton)):
        neighbors = [int(padded[y + 1 + dy, x + 1 + dx]) for dy, dx in _NEIGHBOR_RING]
        neighbors[1] &= 1 - neighbors[0] & 1 - neighbors[2]
        neighbors[3] &= 1 - neighbors[2] & 1 - neighbors[4]
        neighbors[5] &= 1 - neighbors[4] & 1 - neighbors[6]
        neighbors[7] &= 1 - neighbors[6] & 1 - neighbors[0]
        crossing_number = sum(neighbors[i] != neighbors[(i + 1) % 8] for i in range(8)) // 2
        endpoints[y, x] = crossing_number == 1
        branches[y, x] = crossing_number >= 3
    junction_count = int(label(branches)[1])
    return int(endpoints.sum()), junction_count
