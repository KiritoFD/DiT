"""Conservative CPU endpoint joins and short-spur removal for 256px glyph masks."""
from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, label
from skimage.morphology import skeletonize

NEIGHBORS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def _binary_mask(mask):
    source = np.asarray(mask)
    if source.ndim != 2:
        raise ValueError("mask must be HxW")
    if source.dtype == np.bool_:
        return source
    if np.issubdtype(source.dtype, np.integer):
        if source.min() < 0:
            raise ValueError("integer mask must be nonnegative")
        return source > (0 if source.max() <= 1 else 127)
    return source > 0.5


def _topology(skeleton):
    padded = np.pad(skeleton.astype(np.uint8), 1)
    endpoints, branches = np.zeros_like(skeleton), np.zeros_like(skeleton)
    for y, x in zip(*np.nonzero(skeleton)):
        n = [int(padded[y + 1 + dy, x + 1 + dx]) for dy, dx in NEIGHBORS]
        n[1] &= 1 - n[0] & 1 - n[2]
        n[3] &= 1 - n[2] & 1 - n[4]
        n[5] &= 1 - n[4] & 1 - n[6]
        n[7] &= 1 - n[6] & 1 - n[0]
        crossing = sum(n[i] != n[(i + 1) % 8] for i in range(8)) // 2
        endpoints[y, x] = crossing == 1
        branches[y, x] = crossing >= 3
    return endpoints, branches


def _neighbors(point, shape):
    y, x = point
    h, w = shape
    for dy, dx in NEIGHBORS:
        yy, xx = y + dy, x + dx
        if 0 <= yy < h and 0 <= xx < w:
            yield yy, xx


def _endpoint_data(skeleton, distance):
    endpoints, _ = _topology(skeleton)
    result = []
    h, w = skeleton.shape
    for y, x in zip(*np.nonzero(endpoints)):
        inside = [p for p in _neighbors((y, x), skeleton.shape) if skeleton[p]]
        if not inside:
            continue
        neighbor = inside[0]
        tangent = np.array([y - neighbor[0], x - neighbor[1]], dtype=np.float32)
        tangent /= max(float(np.linalg.norm(tangent)), 1e-6)
        result.append(dict(point=(int(y), int(x)), tangent=tangent,
                           width=float(2 * distance[y, x]), component=-1))
    components, count = label(skeleton, structure=np.ones((3, 3)))
    for item in result:
        item["component"] = int(components[item["point"]])
    return result, count


def _hermite(a, b, ta, tb, width_a, width_b, evidence):
    length = float(np.linalg.norm(b - a))
    count = max(4, int(math.ceil(length * 5)))
    ts = np.linspace(0, 1, count, dtype=np.float32)
    h00, h10 = 2 * ts**3 - 3 * ts**2 + 1, ts**3 - 2 * ts**2 + ts
    h01, h11 = -2 * ts**3 + 3 * ts**2, ts**3 - ts**2
    scale = length / 3
    points = (h00[:, None] * a + h10[:, None] * ta * scale
              + h01[:, None] * b + h11[:, None] * tb * scale)
    widths = width_a * (1 - ts) + width_b * ts
    evidence_values = cv2.remap(evidence.astype(np.float32), points[:, 1][None, :],
                                points[:, 0][None, :], cv2.INTER_LINEAR)[0]
    return points, widths, float(evidence_values[1:-1].mean()) if count > 2 else 0.0


def _trace_spur(skeleton, start, branches, max_length):
    queue = deque([(start, [start])])
    seen = {start}
    while queue:
        point, path = queue.popleft()
        if len(path) - 1 >= max_length:
            continue
        for nxt in _neighbors(point, skeleton.shape):
            if not skeleton[nxt] or nxt in seen:
                continue
            if branches[nxt]:
                return path, True
            if len([p for p in _neighbors(nxt, skeleton.shape) if skeleton[p]]) == 1:
                return path + [nxt], False
            queue.append((nxt, path + [nxt]))
            seen.add(nxt)
    return None, False


def repair_mask(mask, evidence=None, min_gap=1, max_gap=4, min_width_ratio=0.6,
                max_width_ratio=1.6, min_evidence=0.06, max_spur_length=6):
    """Add only supported local bridges and erase only short low-confidence spurs."""
    source = np.asarray(mask)
    binary = _binary_mask(source)
    if source.dtype == np.bool_:
        soft = source.astype(np.float32)
    elif np.issubdtype(source.dtype, np.integer):
        soft = source.astype(np.float32) / (1.0 if source.max() <= 1 else 255.0)
    else:
        soft = np.clip(source.astype(np.float32), 0, 1)
    if evidence is not None:
        weak = np.asarray(evidence, dtype=np.float32)
        if weak.shape != binary.shape:
            raise ValueError("evidence shape mismatch")
        if np.issubdtype(np.asarray(evidence).dtype, np.integer):
            weak = weak / (1.0 if weak.max() <= 1 else 255.0)
        weak = np.clip(weak, 0, 1)
    else:
        weak = soft
    if not binary.any():
        return binary.astype(np.uint8), dict(joins=0, removed_spurs=0, added_pixels=0,
                                            removed_pixels=0, reasons={"empty": 1})
    skeleton = skeletonize(binary)
    distance = distance_transform_edt(binary)
    endpoints, component_count = _endpoint_data(skeleton, distance)
    output = binary.copy()
    reasons = {"distance": 0, "direction": 0, "width": 0, "evidence": 0,
               "crossing": 0, "same_component": 0}
    joined_components = set()
    additions = np.zeros_like(binary)
    obstacles = np.ascontiguousarray(binary, dtype=np.uint8)
    for endpoint in endpoints:
        radius = int(math.ceil(endpoint["width"] / 2)) + 1
        cv2.circle(obstacles, (endpoint["point"][1], endpoint["point"][0]), radius, 0, -1)
    joins = []
    candidates = []
    for i, left in enumerate(endpoints):
        for right in endpoints[i + 1:]:
            delta = np.array(right["point"]) - np.array(left["point"])
            gap = float(np.linalg.norm(delta))
            if min_gap <= gap <= max_gap:
                candidates.append((gap, left, right))
    for gap, left, right in sorted(candidates, key=lambda x: x[0]):
        if left["component"] == right["component"]:
            reasons["same_component"] += 1
            continue
        pair = tuple(sorted((left["component"], right["component"])))
        if pair in joined_components:
            reasons["same_component"] += 1
            continue
        alignment = float(np.dot(left["tangent"], right["tangent"]))
        if alignment > -0.35:
            reasons["direction"] += 1
            continue
        width_ratio = min(left["width"], right["width"]) / max(max(left["width"], right["width"]), 1e-6)
        if not min_width_ratio <= width_ratio <= max_width_ratio:
            reasons["width"] += 1
            continue
        a, b = np.array(left["point"], np.float32), np.array(right["point"], np.float32)
        points, widths, evidence_score = _hermite(a, b, left["tangent"], right["tangent"],
                                                   left["width"], right["width"], weak)
        if evidence_score < min_evidence:
            reasons["evidence"] += 1
            continue
        crossing = False
        for (y, x), width in zip(points[1:-1], widths[1:-1]):
            yy, xx = int(round(y)), int(round(x))
            radius = max(1, int(math.ceil(width / 2)))
            y0, y1 = max(0, yy - radius), min(binary.shape[0], yy + radius + 1)
            x0, x1 = max(0, xx - radius), min(binary.shape[1], xx + radius + 1)
            if obstacles[y0:y1, x0:x1].any():
                crossing = True
                break
        if crossing:
            reasons["crossing"] += 1
            continue
        paint = np.zeros(binary.shape, dtype=np.uint8)
        for (y, x), width in zip(points, widths):
            radius = max(1, int(round(width / 2)))
            cv2.circle(paint, (int(round(x)), int(round(y))), radius, 1, -1)
        additions |= (paint > 0) & ~binary
        obstacles |= paint
        joined_components.add(pair)
        joins.append(dict(gap_px=gap, evidence=evidence_score, width_ratio=width_ratio))
    output |= additions

    spur_endpoints, branches = _topology(skeleton)
    spur_endpoints &= ~additions
    remaining_core = skeleton.copy()
    removal = np.zeros_like(binary)
    removed_spurs = 0
    for start in zip(*np.nonzero(spur_endpoints)):
        path, reaches_branch = _trace_spur(skeleton, start, branches, max_spur_length)
        if path is None or not reaches_branch or len(path) < 2:
            continue
        widths = 2 * distance[np.array(path)[:, 0], np.array(path)[:, 1]]
        if float(np.median(widths)) > 3.0 or float(weak[np.array(path)[:, 0], np.array(path)[:, 1]].mean()) > 0.35:
            continue
        branch = np.zeros_like(binary)
        for y, x in path:
            branch[y, x] = True
        erase = cv2.dilate(branch.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        protected = cv2.dilate((remaining_core & ~branch).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        erase &= ~protected
        removal |= erase & output
        remaining_core &= ~branch
        removed_spurs += 1
    output &= ~removal
    added_pixels = int((output & ~binary).sum())
    removed_pixels = int((binary & ~output).sum())
    audit = dict(joins=joins, removed_spurs=removed_spurs, added_pixels=added_pixels,
                 removed_pixels=removed_pixels, endpoint_before=len(endpoints),
                 component_before=int(component_count), reasons=reasons)
    return output.astype(np.uint8), audit


def defect_regions(mask, max_gap=4, max_spur_length=6):
    """Return local regions eligible for learned repair, not a whole-image mask."""
    binary = _binary_mask(mask)
    skeleton = skeletonize(binary)
    distance = distance_transform_edt(binary)
    endpoints, _ = _endpoint_data(skeleton, distance)
    regions = np.zeros(binary.shape, dtype=np.uint8)
    for i, left in enumerate(endpoints):
        for right in endpoints[i + 1:]:
            gap = float(np.linalg.norm(np.array(right["point"]) - left["point"]))
            if left["component"] == right["component"] or not 1 <= gap <= max_gap:
                continue
            if np.dot(left["tangent"], right["tangent"]) > -0.35:
                continue
            width_ratio = min(left["width"], right["width"]) / max(left["width"], right["width"], 1e-6)
            if not 0.6 <= width_ratio <= 1.6:
                continue
            a, b = left["point"], right["point"]
            thickness = max(3, int(round((left["width"] + right["width"]) / 2)))
            cv2.line(regions, (a[1], a[0]), (b[1], b[0]), 1, thickness)
    branches = _topology(skeleton)[1]
    for endpoint in endpoints:
        path, reaches_branch = _trace_spur(skeleton, endpoint["point"], branches, max_spur_length)
        if path is None or not reaches_branch:
            continue
        widths = 2 * distance[np.array(path)[:, 0], np.array(path)[:, 1]]
        if float(np.median(widths)) > 3.0:
            continue
        for y, x in path:
            cv2.circle(regions, (x, y), 2, 1, -1)
    regions = cv2.dilate(regions, np.ones((3, 3), np.uint8)) > 0
    return regions & (distance <= 4)


__all__ = ["repair_mask", "defect_regions", "_topology", "_trace_spur"]
