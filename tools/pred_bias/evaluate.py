"""Score frozen Xingshu logits and train-only attribute prototypes with one protocol."""
import argparse
from collections import defaultdict
from itertools import permutations
import json
from pathlib import Path

import numpy as np


def comparison(panel):
    n = int(panel["n"])
    titles = list(panel["titles"])
    w, c, t = (panel[k][n:] for k in ("writers", "chars", "works"))
    groups = defaultdict(list)
    for i, key in enumerate(zip(t, c, strict=True)):
        groups[key].append(i)
    a, b = np.array([(i, j) for ids in groups.values() for i, j in permutations(ids, 2)
                    if w[i] != w[j]]).T
    pair = np.minimum(w[a], w[b]) * 10 + np.maximum(w[a], w[b])
    ids, inv, counts = np.unique(np.stack([t[a], pair.astype(str), c[a]], axis=1),
                                 axis=0, return_inverse=True, return_counts=True)
    novel = ~np.isin(ids[:, 2], panel["chars"][:n])
    cells = [(title, key) for title in titles for key in sorted(set(ids[:, 1]))]
    cell_id = np.array([cells.index((title, key)) for title, key, char in ids])
    assert len(cells) == 18 and len(np.unique(cell_id[novel])) == 18
    info = dict(titles=titles, pairs=[str(k) for _, k in cells[:6]], decisions=len(a),
                rows=len(np.unique(a)), glyphs=len(np.unique(ids[:, 2])),
                unseen_glyphs=len(np.unique(ids[novel, 2])),
                cells=np.bincount(cell_id).reshape(3, 6).tolist(),
                unseen_cells=np.bincount(cell_id[novel]).reshape(3, 6).tolist())
    slots = np.searchsorted([1, 4, 5, 7], w[a])

    def score(z):
        assert z.shape == (len(w), 4) and np.isfinite(z).all()
        correct = z[a, slots] > z[b, slots]
        per_char = np.bincount(inv, weights=correct) / counts
        means = np.bincount(cell_id, weights=per_char) / np.bincount(cell_id)
        unseen = np.bincount(cell_id[novel], weights=per_char[novel]) / np.bincount(cell_id[novel])
        return dict(macro=means.mean(), unseen=unseen.mean(), micro=correct.mean(),
                    ties=int((z[a, slots] == z[b, slots]).sum()), cells=means.reshape(3, 6).tolist(),
                    unseen_cells=unseen.reshape(3, 6).tolist())

    return info, score


def prototypes(panel, cache, score):
    n = int(panel["n"])
    x = np.load(cache / "attrs.f32.npy")[panel["ids"]].astype(np.float64)
    x = (x - x[:n].mean(0)) / x[:n].std(0).clip(1e-4)
    groups = defaultdict(lambda: defaultdict(list))
    for i, (w, c) in enumerate(zip(panel["writers"][:n], panel["chars"][:n], strict=True)):
        groups[c][w].append(i)
    means, residuals = defaultdict(list), defaultdict(list)
    for by_writer in groups.values():
        if len(by_writer) < 2:
            continue
        center = np.stack([x[idx].mean(0) for idx in by_writer.values()]).mean(0)
        for w, idx in by_writer.items():
            means[w].append(x[idx].mean(0))
            residuals[w].append(means[w][-1] - center)
    results = {}
    for name, values in (("raw", means), ("residual", residuals)):
        proto = np.stack([np.mean(values[w], axis=0) for w in (1, 4, 5, 7)])
        for label, part in (("all", slice(None)), ("G", slice(8)), ("T", slice(8, 16)), ("B", slice(16, 24))):
            results[f"{name}_{label}"] = score(x[n:, part] @ proto[:, part].T)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    root = parser.parse_args().run
    parser_config = json.loads((root / "config.json").read_text())
    panel = dict(np.load(root / "panel.npz"))
    info, score = comparison(panel)
    data = dict(panel=info, results={})
    if "seeds" in parser_config:
        # The original Wave2 follow-up was stopped after the first complete seed.
        assert parser_config["seeds"] == [90, 91, 92]
        parser_config.update(seed=90, study="geometry")
    seed = parser_config["seed"]
    if parser_config["study"] == "geometry":
        data["probes"] = prototypes(panel, Path(parser_config["cache"]), score)
        arms = {arm: (arm, "scores") for arm in ("I", "IA", "F", "FA")}
    else:
        training = {"source": ("raw", "flux"), "mixed": ("mixed",)}[parser_config["study"]]
        arms = {f"{a}_to_{b}": (a, b) for a in training for b in ("raw", "flux")}
    data["results"][seed] = {key: score(np.load(root / f"{seed}_{a}/{b}.npy"))
                             for key, (a, b) in arms.items()}
    (root / "results.json").write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
    print(info)
    for seed, arms in data["results"].items():
        print(seed, {k: (v["macro"], v["unseen"]) for k, v in arms.items()})


if __name__ == "__main__":
    main()
