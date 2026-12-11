"""Zero-touch geometric bridging for fine calligraphy stroke gaps."""
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.morphology import skeletonize


@dataclass
class BridgeResult:
    image: np.ndarray
    bridge_only: np.ndarray
    stats: dict


def _align_std_corridor(fg_bin: np.ndarray, std_gray_u8: np.ndarray, dilate_r: int = 10) -> np.ndarray:
    height, width = fg_bin.shape
    ys, xs = np.where(fg_bin > 0)
    if not len(xs):
        raise ValueError("Empty foreground")
    tx0, tx1, ty0, ty1 = xs.min(), xs.max(), ys.min(), ys.max()
    std_fg = (std_gray_u8 > 127).astype(np.uint8)
    sys_, sxs = np.where(std_fg > 0)
    if not len(sxs):
        raise ValueError("Empty STD glyph")
    sx0, sx1, sy0, sy1 = sxs.min(), sxs.max(), sys_.min(), sys_.max()
    crop = std_fg[sy0:sy1 + 1, sx0:sx1 + 1]
    target_w, target_h = tx1 - tx0 + 1, ty1 - ty0 + 1
    resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    aligned = np.zeros((height, width), dtype=np.uint8)
    aligned[ty0:ty0 + target_h, tx0:tx0 + target_w] = (resized > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_r + 1, 2 * dilate_r + 1))
    return cv2.dilate(aligned, kernel) > 0


def _trace_endpoint(skel: np.ndarray, edt: np.ndarray, start_yx: tuple, max_steps: int = 9):
    path = [start_yx]
    visited = {start_yx}
    previous = None
    current = start_yx
    for _ in range(max_steps):
        y, x = current
        candidates = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if not (0 <= ny < skel.shape[0] and 0 <= nx < skel.shape[1]):
                    continue
                if not skel[ny, nx] or (ny, nx) in visited:
                    continue
                score = 0.0
                if previous is not None:
                    vx, vy = x - previous[1], y - previous[0]
                    norm = max(float(np.hypot(vx, vy)), 1e-6)
                    score = (dx * vx + dy * vy) / norm
                candidates.append((score, ny, nx))
        if not candidates:
            break
        _, ny, nx = max(candidates)
        previous, current = current, (ny, nx)
        visited.add(current)
        path.append(current)
    if len(path) < 2:
        return None
    dy, dx = start_yx[0] - current[0], start_yx[1] - current[1]
    norm = float(np.hypot(dx, dy))
    if norm == 0:
        return None
    radius = float(np.median([edt[y, x] for y, x in path[:min(4, len(path))]]))
    return {
        "pos": np.asarray([start_yx[1], start_yx[0]], dtype=np.float32),
        "tangent": np.asarray([dx, dy], dtype=np.float32) / norm,
        "radius": max(radius, 0.75),
        "path": path,
    }


def _endpoints(skel: np.ndarray):
    neighbors = cv2.filter2D(skel.astype(np.uint8), -1, np.ones((3, 3), dtype=np.uint8)) - skel.astype(np.uint8)
    ys, xs = np.where((skel > 0) & (neighbors == 1))
    return [(int(y), int(x)) for y, x in zip(ys, xs)]


def _hermite_points(p0, p1, d0, d1, count):
    distance = float(np.linalg.norm(p1 - p0))
    c0 = p0.astype(np.float32)
    c1 = (p0 + d0 * distance / 3.0).astype(np.float32)
    c2 = (p1 + d1 * distance / 3.0).astype(np.float32)
    c3 = p1.astype(np.float32)
    t = np.linspace(0.0, 1.0, count, dtype=np.float32)[:, None]
    return ((2 * t ** 3 - 3 * t ** 2 + 1) * c0
            + (t ** 3 - 2 * t ** 2 + t) * c1
            + (-2 * t ** 3 + 3 * t ** 2) * c2
            + (t ** 3 - t ** 2) * c3)


def _render_bridge(shape, p0, p1, d0, d1, r0, r1, supersample=4):
    height, width = shape
    distance = float(np.linalg.norm(p1 - p0))
    count = max(8, int(distance * 4))
    points = _hermite_points(p0, p1, d0, d1, count)
    mask = np.zeros((height * supersample, width * supersample), dtype=np.uint8)
    for index in range(len(points) - 1):
        t = index / max(len(points) - 1, 1)
        radius = ((1.0 - t) * r0 + t * r1) * (1.0 - 0.12 * np.sin(np.pi * t))
        thickness = max(1, int(round(2.0 * max(0.55, float(radius)) * supersample)))
        a = (int(round(points[index][0] * supersample)), int(round(points[index][1] * supersample)))
        b = (int(round(points[index + 1][0] * supersample)), int(round(points[index + 1][1] * supersample)))
        cv2.line(mask, a, b, 255, thickness=thickness, lineType=cv2.LINE_AA)
    for point, radius in ((points[0], r0), (points[-1], r1)):
        center = (int(round(point[0] * supersample)), int(round(point[1] * supersample)))
        cv2.circle(mask, center, max(1, int(round(max(0.55, float(radius)) * supersample))), 255, thickness=-1)
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def _corridor_ratio(points, corridor):
    height, width = corridor.shape
    xs = np.clip(np.rint(points[:, 0]).astype(int), 0, width - 1)
    ys = np.clip(np.rint(points[:, 1]).astype(int), 0, height - 1)
    return float(corridor[ys, xs].mean())


def geometric_bridge(gray_u8: np.ndarray, std_gray_u8: np.ndarray, max_gap: int = 12,
                     min_gap: int = 2, cos_gate: float = 0.866, corridor_ratio: float = 0.80,
                     dot_area: int = 50, dot_skel: int = 6, max_changed_frac: float = 0.02,
                     max_junction_gap: int = 9, min_target_area: int = 100) -> BridgeResult:
    if gray_u8.shape != (256, 256) or std_gray_u8.shape != (64, 64):
        raise ValueError(f"Unexpected shapes: current={gray_u8.shape}, std={std_gray_u8.shape}")
    ink = 1.0 - gray_u8.astype(np.float32) / 255.0
    fg = (gray_u8 < 128).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= 16:
            keep[label] = True
    fg = keep[labels].astype(np.uint8)
    if not fg.any():
        raise ValueError("Empty current glyph")
    corridor = _align_std_corridor(fg, std_gray_u8, dilate_r=10)
    skel = skeletonize(fg.astype(bool))
    edt = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    dot_labels = set()
    for label in range(1, count):
        if not keep[label]:
            continue
        area = int(stats[label, cv2.CC_STAT_AREA])
        skel_count = int((skel & (labels == label)).sum())
        if area <= dot_area and skel_count <= dot_skel:
            dot_labels.add(label)
    endpoints = []
    for yx in _endpoints(skel):
        label = int(labels[yx])
        if label in dot_labels:
            continue
        traced = _trace_endpoint(skel, edt, yx)
        if traced is not None:
            traced["component"] = label
            endpoints.append(traced)
    bridge = np.zeros_like(ink, dtype=np.float32)
    accepted = []
    rejected = {"geometry": 0, "corridor": 0, "same_component": 0, "overlap": 0, "area_budget": 0, "small_target": 0}

    def try_bridge(p0, p1, d0, d1, r0, r1, kind):
        distance = float(np.linalg.norm(p1 - p0))
        if distance < min_gap or distance > max_gap:
            return False
        points = _hermite_points(p0, p1, d0, d1, max(8, int(distance * 3)))
        ratio = _corridor_ratio(points, corridor)
        if ratio < corridor_ratio:
            rejected["corridor"] += 1
            return False
        for old in accepted:
            if float(np.linalg.norm(points.mean(axis=0) - old["midpoint"])) < 2.0:
                rejected["overlap"] += 1
                return False
        bridge_piece = _render_bridge(ink.shape, p0, p1, d0, d1, r0, r1)
        candidate = np.maximum(bridge, bridge_piece)
        if float((np.maximum(ink, candidate) > ink + 1e-6).mean()) > max_changed_frac:
            rejected["area_budget"] += 1
            return False
        bridge[:] = candidate
        accepted.append({"midpoint": points.mean(axis=0).tolist(), "kind": kind, "distance": distance,
                         "corridor_ratio": ratio, "p0": p0.tolist(), "p1": p1.tolist(),
                         "r0": float(r0), "r1": float(r1)})
        return True

    for i in range(len(endpoints)):
        for j in range(i + 1, len(endpoints)):
            a, b = endpoints[i], endpoints[j]
            if a["component"] == b["component"]:
                rejected["same_component"] += 1
                continue
            delta = b["pos"] - a["pos"]
            distance = float(np.linalg.norm(delta))
            if distance < min_gap or distance > max_gap:
                continue
            direction = delta / max(distance, 1e-6)
            if float(np.dot(a["tangent"], direction)) < cos_gate or float(np.dot(b["tangent"], -direction)) < cos_gate:
                rejected["geometry"] += 1
                continue
            try_bridge(a["pos"], b["pos"], a["tangent"], b["tangent"], a["radius"], b["radius"], "endpoint")

    for endpoint in endpoints:
        component = endpoint["component"]
        other = (fg > 0) & (labels != component)
        for label in dot_labels:
            other &= labels != label
        if not other.any():
            continue
        hit = None
        for distance in np.arange(min_gap, max_junction_gap + 0.5, 0.5):
            point = endpoint["pos"] + endpoint["tangent"] * float(distance)
            x, y = int(round(point[0])), int(round(point[1]))
            if not (0 <= x < fg.shape[1] and 0 <= y < fg.shape[0]):
                break
            if other[y, x]:
                target_label = int(labels[y, x])
                if int(stats[target_label, cv2.CC_STAT_AREA]) < min_target_area:
                    rejected["small_target"] += 1
                    break
                hit = point
                break
        if hit is None:
            continue
        target_radius = float(edt[int(round(hit[1])), int(round(hit[0]))])
        try_bridge(endpoint["pos"], hit, endpoint["tangent"], endpoint["tangent"],
                   endpoint["radius"], max(target_radius, 0.75), "junction")

    merged = np.maximum(ink, bridge)
    output = gray_u8.copy()
    add_mask = bridge > ink + 1e-6
    output[add_mask] = np.clip((1.0 - bridge[add_mask]) * 255.0, 0, 255).astype(np.uint8)
    bridge_only = np.clip(bridge * 255.0, 0, 255).astype(np.uint8)
    changed = output != gray_u8
    before_components = int(cv2.connectedComponentsWithStats(fg, connectivity=8)[0] - 1)
    after_mask = (output < 128).astype(np.uint8)
    after_count, after_labels, after_stats, _ = cv2.connectedComponentsWithStats(after_mask, connectivity=8)
    after_keep = np.zeros(after_count, dtype=bool)
    for label in range(1, after_count):
        after_keep[label] = int(after_stats[label, cv2.CC_STAT_AREA]) >= 16
    after_components = int(after_keep.sum())
    stats = {
        "endpoints": len(endpoints),
        "dot_components": len(dot_labels),
        "bridges": len(accepted),
        "endpoint_bridges": sum(item["kind"] == "endpoint" for item in accepted),
        "junction_bridges": sum(item["kind"] == "junction" for item in accepted),
        "rejected": rejected,
        "accepted_bridges": accepted,
        "components_before": before_components,
        "components_after": after_components,
        "changed_pixels": int(changed.sum()),
        "changed_frac": float(changed.mean()),
        "only_darkened": bool(np.all(output <= gray_u8)),
    }
    return BridgeResult(image=output, bridge_only=bridge_only, stats=stats)
