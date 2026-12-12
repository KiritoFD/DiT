"""Shape-only grouping within labels plus row-matched cross-view audit."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform

from tools.pred_bias.glyph.extract import MASTER, OUT


def partition(x):
    distance = pdist(x, metric="euclidean")
    labels = cut_tree(linkage(distance, method="ward"), n_clusters=2).ravel()
    d = squareform(distance)
    hot = np.eye(2)[labels]
    size = hot.sum(0)
    mean = (d @ hot) / np.maximum(1, size - hot)
    a, b = mean[np.arange(len(x)), labels], mean[np.arange(len(x)), 1-labels]
    silhouette = (b - a) / np.maximum(1e-12, np.maximum(a, b))
    silhouette[size[labels] == 1] = 0
    return labels, float(silhouette.mean())


def hidden_pair(features, left, right):
    # Group by shape first. Restore membership only to score the two possible assignments.
    ids = sorted(left + right)
    pred, strength = partition(features[ids])
    truth = np.isin(ids, right)
    counts = np.bincount(truth * 2 + pred, minlength=4).reshape(2, 2)
    balanced = np.diag(counts / counts.sum(1, keepdims=True)).mean()
    if balanced < .5:
        counts, balanced = counts[:, ::-1], 1 - balanced
    return dict(balanced=float(balanced), counts=counts.tolist(), silhouette=strength)


def main():
    with MASTER.open(encoding="utf-8-sig") as stream:
        rows = [(r["img_id"], r["character_literal"], r["script_id"], r["writer_id"]) for r in csv.DictReader(stream)]
    v = np.load(OUT / "features.npy")
    assert len(v) == len(rows)
    valid = (np.linalg.norm(v, axis=2) > 0).all(1)
    groups = defaultdict(list)
    for i, (_, c, s, _) in enumerate(rows):
        if valid[i]:
            groups[c, s].append(i)
    pre, flux, raw = v.transpose(1, 0, 2)
    d_raw = 1 - np.einsum("ij,ij->i", pre, raw)
    d_flux = 1 - np.einsum("ij,ij->i", pre, flux)
    d_change = 1 - np.einsum("ij,ij->i", raw, flux)
    out = OUT.parent
    labels = np.full(len(rows), -1)
    score = {}
    with (out / "groups.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["literal", "script", "n0", "n1", "silhouette", "common_writers"])
        for key, ids in groups.items():
            if len(ids) < 4:
                continue
            pred, strength = partition(raw[ids])
            labels[ids] = pred
            score[key] = strength
            authors = [{rows[i][3] for i in ids if labels[i] == k} for k in (0, 1)]
            writer.writerow([*key, *np.bincount(pred), round(strength, 5), len(authors[0] & authors[1])])
    with (out / "review.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row", "img_id", "literal", "script", "writer", "raw_group", "pre_raw", "pre_flux", "raw_flux"])
        for i, row in enumerate(rows):
            ds = [round(float(a[i]), 6) for a in (d_raw, d_flux, d_change)] if valid[i] else [""]*3
            writer.writerow([i, *row, labels[i], *ds])
    summary = dict(rows=len(rows), common=int(valid.sum()), groups=len(score),
                   partitioned_rows=int((labels>=0).sum()), distributions={}, tests=[])
    for c in ("全部", "一", "壹", "二", "三", "十", "書", "人"):
        ids = np.array([i for i, r in enumerate(rows) if valid[i] and (c == "全部" or r[1] == c)])
        quantiles = [np.percentile(a[ids], [50, 90, 99]).tolist() for a in (d_raw, d_flux, d_change)]
        summary["distributions"][c] = dict(n=len(ids), pre_raw=quantiles[0], pre_flux=quantiles[1],
                                          raw_flux=quantiles[2], closer_raw=int((d_raw[ids]<d_flux[ids]).sum()))
    for pair in ("一壹", "二三", "十拾", "万萬", "后後", "人入", "己已"):
        for script in ("0", "3"):
            left, right = [groups[c, script] for c in pair]
            if min(len(left), len(right)) < 2:
                continue
            item = dict(pair=pair, script=script, n=[len(left), len(right)])
            for name, x in (("raw", raw), ("pre", pre), ("flux", flux)):
                item[name] = hidden_pair(x, left, right)
            summary["tests"].append(item)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
    print(summary["distributions"], summary["tests"][:2])


if __name__ == "__main__":
    main()
