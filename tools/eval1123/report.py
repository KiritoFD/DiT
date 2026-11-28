"""Summaries with explicit denominators, and exact empirical W1 on 256 projections."""
import csv
from collections import defaultdict

import numpy as np
from numba import njit

from .geometry import compute_comp_w1, _COMP_COLS

PHYSICAL = ("bg_fog", "edge_blur", "speckle_cnt", "border_ink", "micro_break", "contour_rough")
OCR = ("ocr_top1", "ocr_top5", "ocr_nll", "ocr_entropy", "std_feat_cos")
SPLITS = ("seen_all", "cross_script", "cross_writer", "ufsc")


def load_metrics(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    for r in records:
        for k in ("img_id", "writer_id", "script_id"):
            r[k] = int(r[k])
        for k in PHYSICAL + OCR + tuple(_COMP_COLS):
            r[k] = float(r[k]) if r[k] else None
    return records


def buckets(records):
    out = defaultdict(list)
    for r in records:
        writer = r["writer_id"]
        out["overall"].append(r)
        out["ocr_oov" if r["ocr_nll"] is None else "ocr_in_vocab"].append(r)
        out[r["split"]].append(r)
        out[f"writer_{writer}"].append(r)
        out[f'{r["split"]}/writer_{writer}'].append(r)
        out[f'script_{r["script_id"]}'].append(r)
        out["huaisu" if writer == 6 else "other_7_writers"].append(r)
        out["actual_cursive" if r["script_id"] == 8 else "actual_non_cursive"].append(r)
    return out


def group_rows(records):
    result = defaultdict(list)
    for r in records:
        result[r["group"]].append(r)
    return result


def writer_rows(records):
    result = defaultdict(list)
    for r in records:
        result[r["writer_id"]].append(r)
    return result


def write_rows(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def summarize_metrics(data, selected, out):
    groups = group_rows([r for r in data if r["group"] != "flux_ref"])
    groups["Clean_FLUX"] = selected
    refs = writer_rows(selected)
    summary, geometry = [], []
    for name, rs in groups.items():
        for part, group in buckets(rs).items():
            values = {}
            for k in PHYSICAL + OCR:
                finite = [r[k] for r in group if r[k] is not None]
                values[k] = float(np.mean(finite)) if finite else None
            summary.append(dict(variant=name, slice=part, n=len(group),
                                ocr_n=sum(r["ocr_nll"] is not None for r in group),
                                blank_n=sum(r["ink_ratio"] == 0 for r in group), **values))
            if name == "Clean_FLUX":
                continue
            for w, samples in sorted(writer_rows(group).items()):
                distance, features = compute_comp_w1(samples, refs[w])
                rs_same_script = {r["script_id"] for r in samples}
                ref_scripts = {r["script_id"] for r in refs[w]}
                geometry.append(dict(variant=name, slice=part, writer_id=w, n=len(samples),
                                     ref_n=len(refs[w]), d_geom=distance,
                                     reference_has_all_scripts=rs_same_script <= ref_scripts, **features))
    write_rows(out / "morphology_ocr_by_slice.csv", summary)
    write_rows(out / "geometry_by_writer_slice.csv", geometry)


@njit(cache=True)
def projected_w1(query, ref, prefix):
    """Integrate absolute quantile difference exactly for unequal empirical sample counts."""
    dims, n = query.shape
    m = ref.shape[1]
    total = 0.0
    for k in range(dims):
        for i in range(n):
            v = float(query[k, i])
            split = np.searchsorted(ref[k], v)
            left, rem_left = divmod(i * m, n)
            right, rem_right = divmod((i + 1) * m, n)
            cut = min(split, right)
            full_right = v * (2 * cut - right) + prefix[k, right] - 2 * prefix[k, cut]
            cut = min(split, left)
            full_left = v * (2 * cut - left) + prefix[k, left] - 2 * prefix[k, cut]
            right_frac = abs(v - ref[k, right]) * rem_right / n if rem_right else 0.0
            left_frac = abs(v - ref[k, left]) * rem_left / n if rem_left else 0.0
            total += (full_right - full_left + right_frac - left_frac) / m
    return total / dims


def sorted_query(points):
    return np.ascontiguousarray(np.sort(points.T, axis=1))


def reference(points):
    ordered = sorted_query(points)
    prefix = np.zeros((len(ordered), ordered.shape[1]+1), dtype=np.float64)
    np.cumsum(ordered, axis=1, dtype=np.float64, out=prefix[:, 1:])
    return ordered, prefix


def summarize_patches(data, offsets, points, out):
    by_group = group_rows([dict(r, offset=i) for i, r in enumerate(data)])

    def cloud(records):
        spans = [points[offsets[r["offset"]]:offsets[r["offset"]+1]] for r in records]
        return np.concatenate(spans, axis=0)

    clean = by_group.pop("flux_ref")
    references = {w: reference(cloud(rs)) for w, rs in writer_rows(clean).items()}
    result = []
    for name, rs in by_group.items():
        partitions = {"overall": rs}
        for split in SPLITS:
            partitions[split] = [r for r in rs if r["split"] == split]
        for s in (0, 3, 8):
            partitions[f"script_{s}"] = [r for r in rs if r["script_id"] == s]
        for part, images in partitions.items():
            for w, subset in sorted(writer_rows(images).items()):
                x = cloud(subset)
                if not len(x):
                    continue
                q = sorted_query(x)
                distances = {j: float(projected_w1(q, *r)) for j, r in references.items()}
                wrong = min((j for j in distances if j != w), key=distances.get)
                result.append(dict(variant=name, slice=part, writer_id=w, n=len(subset), n_tokens=len(x),
                                   swd=distances[w], ssr=distances[w]/distances[wrong],
                                   nearest_wrong_writer=wrong, **{f"w{j}_swd": distances[j] for j in range(8)}))
        print(f"SWD {name}", flush=True)
    write_rows(out / "patch_swd_by_writer_slice.csv", result)

    # Baseline: two disjoint image subsets of each writer's synthetic references.
    # This establishes a scale but is not an independent human style classifier.
    calibration = []
    for w, rs in sorted(writer_rows(clean).items()):
        q = sorted_query(cloud(rs[::5]))
        same = float(projected_w1(q, *reference(cloud([r for i, r in enumerate(rs) if i % 5]))))
        other = min(float(projected_w1(q, *r)) for j, r in references.items() if j != w)
        calibration.append(dict(writer_id=w, n=len(rs[::5]), swd=same, nearest_wrong_swd=other, ssr=same/other))
    write_rows(out / "patch_reference_calibration.csv", calibration)
