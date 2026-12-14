"""CPU structural distances for character-label verification."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import convolve, distance_transform_edt, label
from skimage.morphology import skeletonize

CANVAS = 128
GLYPH_SIZE = 96
ANGLE_BINS = 12
RADII = (2, 4, 8, 12)
MIN_DIRECTION_CONFIDENCE = 0.15
COMPLEXITY_WEIGHT = 0.12
MIN_COMPONENT_PIXELS = 3


def shape_complexity(skeleton):
    neighbors = convolve(skeleton.astype(np.int16), np.ones((3, 3), np.int16), mode="constant", cval=0) - skeleton
    return {
        "pixels": int(skeleton.sum()),
        "endpoints": int((skeleton & (neighbors == 1)).sum()),
        "junctions": int((skeleton & (neighbors >= 3)).sum()),
        "components": int(label(skeleton)[1]),
    }


def complexity_distance(p, q):
    length = abs(p["pixels"] - q["pixels"]) / max(p["pixels"] + q["pixels"], 1)
    endpoints = abs(p["endpoints"] - q["endpoints"]) / max(p["endpoints"] + q["endpoints"], 1)
    junctions = abs(p["junctions"] - q["junctions"]) / max(p["junctions"] + q["junctions"], 1)
    components = abs(p["components"] - q["components"]) / max(p["components"] + q["components"], 1)
    return 0.5 * length + 0.2 * endpoints + 0.2 * junctions + 0.1 * components


def normalize_skeleton(skeleton, u, v):
    ys, xs = np.nonzero(skeleton)
    if len(xs) == 0:
        raise ValueError("Empty skeleton")
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    crop_h, crop_w = y1 - y0, x1 - x0
    scale = GLYPH_SIZE / max(crop_h, crop_w)
    size = (max(1, round(crop_w * scale)), max(1, round(crop_h * scale)))
    mask = cv2.resize(skeleton[y0:y1, x0:x1].astype(np.float32), size, interpolation=cv2.INTER_AREA)
    canvas = np.zeros((CANVAS, CANVAS), np.float32)
    top = (CANVAS - size[1]) // 2
    left = (CANVAS - size[0]) // 2
    canvas[top:top + size[1], left:left + size[0]] = mask
    normalized = skeletonize(canvas >= 0.5)
    if not normalized.any():
        normalized = canvas >= 0.5
    labels, _ = label(normalized)
    sizes = np.bincount(labels.reshape(-1))
    keep = sizes >= MIN_COMPONENT_PIXELS
    keep[0] = False
    if not keep.any():
        keep[int(np.argmax(sizes[1:]) + 1)] = True
    normalized = keep[labels]

    direction = np.zeros((CANVAS, CANVAS, 2), np.float32)
    crop_u = cv2.resize(u[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA)
    crop_v = cv2.resize(v[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA)
    direction[top:top + size[1], left:left + size[0], 0] = crop_u
    direction[top:top + size[1], left:left + size[0], 1] = crop_v
    return normalized, direction[:, :, 0], direction[:, :, 1]


def prepare_shape(skeleton, u, v):
    skeleton, u, v = normalize_skeleton(skeleton, u, v)
    ys, xs = np.nonzero(skeleton)
    magnitude = np.hypot(u[ys, xs], v[ys, xs])
    angle = np.mod(np.arctan2(v[ys, xs], u[ys, xs]), np.pi)
    bins = np.floor(angle * ANGLE_BINS / np.pi).astype(np.int16) % ANGLE_BINS
    bins[magnitude < MIN_DIRECTION_CONFIDENCE] = ANGLE_BINS
    confidence = np.clip(magnitude, 0.0, 1.0)
    distance = distance_transform_edt(~skeleton)
    bin_distances = []
    for bin_id in range(ANGLE_BINS + 1):
        mask = np.zeros_like(skeleton)
        selected = ys[bins == bin_id], xs[bins == bin_id]
        mask[selected] = True
        bin_distances.append(distance_transform_edt(~mask) if mask.any() else None)
    return ys, xs, bins, confidence, distance, bin_distances, int(skeleton.sum())


def directed_distance(shape, target, orientation_penalty_px):
    ys, xs, bins, confidence, _, _, _ = shape
    _, _, _, _, target_distance, target_bins, _ = target
    distance = target_distance[ys, xs]
    coverage = tuple(float((distance <= radius).mean()) for radius in RADII)
    directional = distance.astype(np.float32, copy=True)
    known = bins < ANGLE_BINS
    if known.any():
        best = np.full(int(known.sum()), np.inf, np.float32)
        known_bins = bins[known]
        known_confidence = confidence[known]
        for target_bin, target_map in enumerate(target_bins):
            if target_map is None:
                continue
            candidate = target_map[ys[known], xs[known]].astype(np.float32)
            if target_bin < ANGLE_BINS:
                delta = np.abs(known_bins - target_bin)
                delta = np.minimum(delta, ANGLE_BINS - delta)
                penalty = orientation_penalty_px * delta / (ANGLE_BINS / 2)
                candidate = candidate + penalty * known_confidence
            best = np.minimum(best, candidate)
        directional[known] = best
    directional_coverage = tuple(float((directional <= radius).mean()) for radius in RADII)
    return (
        float(distance.mean() / CANVAS),
        float(directional.mean() / CANVAS),
        coverage,
        directional_coverage,
    )


def compare_ready(p, q, orientation_penalty_px):
    p_y, p_x, _, _, _, _, _ = p
    q_y, q_x, _, _, _, _, _ = q
    p_mask = np.zeros((CANVAS, CANVAS), bool)
    q_mask = np.zeros((CANVAS, CANVAS), bool)
    p_mask[p_y, p_x] = True
    q_mask[q_y, q_x] = True
    intersection = int((p_mask & q_mask).sum())
    union = int((p_mask | q_mask).sum())
    p_complexity = shape_complexity(p_mask)
    q_complexity = shape_complexity(q_mask)
    complexity = complexity_distance(p_complexity, q_complexity)
    extra, directional_extra, extra_cov, directional_extra_cov = directed_distance(p, q, orientation_penalty_px)
    missing, directional_missing, missing_cov, directional_missing_cov = directed_distance(q, p, orientation_penalty_px)
    directional_symmetric = (directional_extra + directional_missing) / 2
    return {
        "skeleton_iou": intersection / union if union else 1.0,
        "chamfer_extra": extra,
        "chamfer_missing": missing,
        "chamfer_symmetric": (extra + missing) / 2,
        "directional_extra": directional_extra,
        "directional_missing": directional_missing,
        "directional_symmetric": directional_symmetric,
        "complexity": complexity,
        "adjusted_directional": directional_symmetric + COMPLEXITY_WEIGHT * complexity,
        "gt_endpoints": p_complexity["endpoints"],
        "gt_junctions": p_complexity["junctions"],
        "gt_components": p_complexity["components"],
        "std_endpoints": q_complexity["endpoints"],
        "std_junctions": q_complexity["junctions"],
        "std_components": q_complexity["components"],
        "extra_cov_2": extra_cov[0],
        "extra_cov_4": extra_cov[1],
        "extra_cov_8": extra_cov[2],
        "extra_cov_12": extra_cov[3],
        "missing_cov_2": missing_cov[0],
        "missing_cov_4": missing_cov[1],
        "missing_cov_8": missing_cov[2],
        "missing_cov_12": missing_cov[3],
        "directional_extra_cov_2": directional_extra_cov[0],
        "directional_extra_cov_4": directional_extra_cov[1],
        "directional_extra_cov_8": directional_extra_cov[2],
        "directional_extra_cov_12": directional_extra_cov[3],
        "directional_missing_cov_2": directional_missing_cov[0],
        "directional_missing_cov_4": directional_missing_cov[1],
        "directional_missing_cov_8": directional_missing_cov[2],
        "directional_missing_cov_12": directional_missing_cov[3],
        "gt_skeleton_pixels": p_complexity["pixels"],
        "std_skeleton_pixels": q_complexity["pixels"],
    }


def compare_prepared(p_skeleton, p_u, p_v, q, orientation_penalty_px):
    return compare_ready(prepare_shape(p_skeleton, p_u, p_v), q, orientation_penalty_px)


def compare_shapes(p_skeleton, p_u, p_v, q_skeleton, q_u, q_v, orientation_penalty_px):
    q = prepare_shape(q_skeleton, q_u, q_v)
    return compare_prepared(p_skeleton, p_u, p_v, q, orientation_penalty_px)
