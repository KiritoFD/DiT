"""No-reference ink morphology, adapted from the supplied protocol."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from skimage.morphology import skeletonize

_NBR_K = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
_COMP_COLS = ["ink_ratio", "bbox_fill", "aspect_log", "cog_offset", "angle", "sw_mean", "sw_cv", "convexity"]

def _trace_outward_vec(skel, y, x, steps=4):
    h, w = skel.shape
    cy, cx = y, x
    visited = {(y, x)}
    for _ in range(steps):
        nxt = None
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and skel[ny, nx] and (ny, nx) not in visited:
                    nxt = (ny, nx)
                    break
            if nxt is not None:
                break
        if nxt is None:
            break
        visited.add(nxt)
        cy, cx = nxt
    v = np.array([y - cy, x - cx], dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else np.zeros(2, dtype=np.float64)

def eval_single_image(img_path):
    gray = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Unreadable image: {img_path}")
    if gray.shape != (256, 256):
        gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    img = gray.astype(np.float32) / 255.0
    ink = 1.0 - img
    inv_u8 = 255 - gray
    otsu_thr, _ = cv2.threshold(inv_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = int(np.clip(otsu_thr, 64, 192))
    raw_b = (inv_u8 >= thr).astype(np.uint8)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(raw_b, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 16
    keep[0] = False
    clean_b = keep[labels].astype(np.uint8)
    tiny_ids = np.flatnonzero(~keep[1:]) + 1

    dist_to_clean = cv2.distanceTransform(1 - clean_b, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dmin = np.full(n_lbl, np.inf)
    if len(tiny_ids):
        sel = raw_b.astype(bool) & ~clean_b.astype(bool)
        np.minimum.at(dmin, labels[sel], dist_to_clean[sel])
    speckle_cnt = int((dmin[tiny_ids] > 4.0).sum())

    border_mask = np.ones((256, 256), dtype=bool)
    border_mask[8:-8, 8:-8] = False
    border_ink = float(raw_b[border_mask].mean())

    bg_mask = dist_to_clean > 5.0
    bg_fog = float(ink[bg_mask].mean()) if bg_mask.any() else 0.0

    contours, _ = cv2.findContours(clean_b, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    l_raw, l_smooth = 0.0, 0.0
    for c in contours:
        pts = c[:, 0, :].astype(np.float64)
        lr = cv2.arcLength(c, True)
        l_raw += lr
        if len(pts) >= 12:
            closed = np.vstack([pts, pts[0]])
            arc = np.r_[0, np.linalg.norm(np.diff(closed, axis=0), axis=1).cumsum()]
            uniform = np.linspace(0, arc[-1], max(3, round(arc[-1])), endpoint=False)
            sigma = 2.0 / (arc[-1] / len(uniform))
            sx = gaussian_filter1d(np.interp(uniform, arc, closed[:, 0]), sigma=sigma, mode="wrap")
            sy = gaussian_filter1d(np.interp(uniform, arc, closed[:, 1]), sigma=sigma, mode="wrap")
            diff = np.diff(np.column_stack([sx, sy]), axis=0, append=[[sx[0], sy[0]]])
            l_smooth += float(np.linalg.norm(diff, axis=1).sum())
        else:
            l_smooth += lr
    contour_rough = (l_raw - l_smooth) / (l_smooth + 1e-6)
    edge_blur = float(((img > 0.15) & (img < 0.85)).sum()) / (l_raw + 1e-6)

    ys, xs = np.nonzero(clean_b)
    if len(ys) == 0:
        return {
            "bg_fog": bg_fog, "edge_blur": edge_blur, "speckle_cnt": float(speckle_cnt),
            "border_ink": border_ink, "micro_break": 0.0, "contour_rough": contour_rough,
            "ink_ratio": 0.0, "bbox_fill": 0.0, "aspect_log": 0.0, "cog_offset": 1.0,
            "angle": 0.0, "sw_mean": 0.0, "sw_cv": 0.0, "convexity": 0.0,
        }

    skel = skeletonize(clean_b > 0).astype(np.uint8)
    edt = cv2.distanceTransform(clean_b, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    widths = 2.0 * edt[skel > 0]
    sw_mean = float(widths.mean()) if len(widths) else 0.0
    sw_cv = float(widths.std() / (sw_mean + 1e-6)) if len(widths) else 0.0

    _, c_lbl = cv2.connectedComponents(clean_b, connectivity=8)
    nbr = cv2.filter2D(skel, cv2.CV_8U, _NBR_K, borderType=cv2.BORDER_CONSTANT)
    eps = np.argwhere((skel == 1) & (nbr == 1))
    micro_break = 0
    if len(eps) >= 2:
        vecs = np.array([_trace_outward_vec(skel, int(y), int(x)) for y, x in eps])
        ep_lbls = c_lbl[eps[:, 0], eps[:, 1]]
        dmat = cdist(eps, eps)
        ii, jj = np.where(np.triu((dmat >= 2.0) & (dmat <= 12.0), k=1))
        for i, j in zip(ii, jj):
            if ep_lbls[i] == ep_lbls[j]:
                continue
            vij = (eps[j] - eps[i]).astype(np.float64) / dmat[i, j]
            if np.dot(vecs[i], vij) > 0.55 and np.dot(vecs[j], -vij) > 0.55:
                micro_break += 1

    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    bw, bh = float(x1 - x0 + 1), float(y1 - y0 + 1)
    area = float(len(ys))
    cog_x, cog_y = float(xs.mean()), float(ys.mean())
    cog_offset = float(np.hypot(cog_x - 0.5 * (x0 + x1), cog_y - 0.5 * (y0 + y1)) / max(bw, bh))
    m = cv2.moments(clean_b)
    angle = 0.5 * np.arctan2(2.0 * m["mu11"], m["mu20"] - m["mu02"])
    hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))
    hull_mask = np.zeros_like(clean_b)
    cv2.fillConvexPoly(hull_mask, hull, 1)
    hull_area = float(hull_mask.sum())
    convexity = area / (hull_area + 1e-6)

    return {
        "bg_fog": bg_fog,
        "edge_blur": edge_blur,
        "speckle_cnt": float(speckle_cnt),
        "border_ink": border_ink,
        "micro_break": float(micro_break),
        "contour_rough": float(contour_rough),
        "ink_ratio": area / 65536.0,
        "bbox_fill": area / (bw * bh),
        "aspect_log": float(np.log(bw / bh)),
        "cog_offset": cog_offset,
        "angle": float(angle),
        "sw_mean": sw_mean,
        "sw_cv": sw_cv,
        "convexity": float(convexity),
    }

def compute_comp_w1(gen_records, ref_records):
    if not gen_records or not ref_records:
        return None, {}
    dists = []
    for k in _COMP_COLS:
        g = np.array([r[k] for r in gen_records], dtype=np.float64)
        r = np.array([r[k] for r in ref_records], dtype=np.float64)
        dists.append(wasserstein_distance(g, r) / (r.std() + 1e-6))
    return float(np.mean(dists)), dict(zip(_COMP_COLS, dists))
