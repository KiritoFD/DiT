"""Run the frozen, no-training first-round evaluation on the local archive."""
import csv
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from .geometry import eval_single_image
from .vision import ocr, patch_projections

ROOT = Path("assets/remote96_eval_20261121")
OUT = ROOT / "five_dimension_eval_1123"
TOP = Path("assets/new8_20261115")
FLUX = Path("assets/klein_quality256_capacity/train_enhanced.csv")
BANK = Path("assets/moss_recovery_20261116/data")
ASSETS = ROOT / "ocr_assets/duguang_singlechar"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, data):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def inputs():
    train = rows(TOP / "train_binary.csv")
    assert len(train) == 16228
    k1 = {r["character"] for r in train}
    k2 = {(r["calligrapher_id"], r["character"]) for r in train}
    k3 = {(r["calligrapher_id"], r["script_id"], r["character"]) for r in train}

    def record(r, group, path, ref=False):
        w, s, c = (r["calligrapher_id"] if ref else r["writer_id"]), r["script_id"], r["character"]
        label = ("clean_pool" if ref else "seen_all" if (w, s, c) in k3 else
                 "cross_script" if (w, c) in k2 else "cross_writer" if c in k1 else "ufsc")
        return dict(group=group, img_id=int(r["img_id"]), writer_id=int(w),
                    writer=r["calligrapher"] if ref else r["writer"], script_id=int(s),
                    character=c, split=label, path=str(path))

    source = rows(ROOT / "image_index.csv")
    test = [r for r in source if r["variant"] == "base20k"]
    assert len(test) == 200
    predicted = [record(r, r["variant"], ROOT / "eval/samples" / r["variant"] / f'{r["img_id"]}.png') for r in source]
    gt = [record(r, group, ROOT / "eval" / folder / f'{r["img_id"]}.png')
          for group, folder in [("GT_raw", "gt_raw"), ("GT_binary", "gt_binary")] for r in test]
    refs = [record(r, "flux_ref", r["image_path"], ref=True) for r in rows(FLUX)]
    assert len(predicted) == 3000 and len(refs) == 16228
    assert len(set((r["group"], r["img_id"]) for r in predicted + gt + refs)) == 19628
    assert Counter(r["split"] for r in predicted if r["group"] == "base20k") == {
        "seen_all": 86, "cross_script": 16, "cross_writer": 79, "ufsc": 19,
    }
    return predicted + gt + refs


def geom_all(paths):
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 1), initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        return list(pool.map(eval_single_image, paths, chunksize=32))


def select_reference(data):
    eval_chars = {r["character"] for r in data if r["group"] == "base20k"}
    rng = np.random.default_rng(1123)
    picked, audit = [], []
    for writer in range(8):
        all_rows = [r for r in data if r["group"] == "flux_ref" and r["writer_id"] == writer]
        candidates = [r for r in all_rows if r["character"] not in eval_chars and
                      r["ink_ratio"] > 0 and r["border_ink"] <= .005]
        speckle_max = float(np.quantile([r["speckle_cnt"] for r in candidates], .90, method="higher"))
        covered = [r for r in candidates if r["speckle_cnt"] <= speckle_max and r["ocr_nll"] is not None]
        low_nll = float(np.quantile([r["ocr_nll"] for r in covered], .80))
        accepted = sorted((r for r in covered if r["ocr_nll"] <= low_nll), key=lambda r: r["img_id"])
        count = min(500, len(accepted))
        assert count > 0, writer
        chosen = [accepted[i] for i in sorted(rng.choice(len(accepted), count, replace=False))]
        picked.extend(chosen)
        audit.append(dict(writer_id=writer, writer=chosen[0]["writer"], source=len(all_rows),
                          border_and_char_pass=len(candidates), speckle_limit=speckle_max,
                          speckle_and_vocab_pass=len(covered), nll_p80=low_nll,
                          accepted=len(accepted), selected=count,
                          selected_top1=float(np.mean([r["ocr_top1"] for r in chosen])),
                          selected_top5=float(np.mean([r["ocr_top5"] for r in chosen]))))
    return picked, audit


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the local vision stages")
    torch.cuda.set_per_process_memory_fraction(.25)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    began = time.monotonic()
    data = inputs()
    cache = OUT / "per_image.csv"
    if cache.exists():
        from .report import load_metrics
        data = load_metrics(cache)
    else:
        write_json(OUT / "status.json", dict(state="ocr_and_morphology", records=len(data)))
        with ThreadPoolExecutor(max_workers=1) as pool:
            morph = pool.submit(geom_all, [r["path"] for r in data])
            optical = list(ocr(data, ASSETS, BANK))
            assert len(optical) == len(data)
            for r, a, b in zip(data, morph.result(), optical, strict=True):
                r.update(a, **b)
        write_csv(cache, data)
    selected, audit = select_reference(data)
    write_csv(OUT / "clean_reference.csv", selected)
    write_csv(OUT / "clean_reference_audit.csv", audit)
    from .report import summarize_metrics, summarize_patches
    summarize_metrics(data, selected, OUT)
    torch.cuda.empty_cache()
    patch_data = [r for r in data if r["group"] != "flux_ref"] + selected
    path = OUT / "patch_projections.npz"
    if not path.exists():
        write_json(OUT / "status.json", dict(state="dino_patch", records=len(patch_data)))
        arrays = list(patch_projections(patch_data))
        counts = np.array([len(a) for a in arrays], dtype=np.int32)
        raw = np.concatenate(arrays)
        del arrays
        temporary = path.with_suffix(".tmp.npz")
        np.savez(temporary, offsets=np.r_[0, counts.cumsum()], points=raw)
        temporary.replace(path)
    write_json(OUT / "status.json", dict(state="distributions", records=len(patch_data)))
    with np.load(path) as f:
        offsets, raw = f["offsets"], f["points"]
    assert len(offsets) == 1 + len(patch_data)
    summarize_patches(patch_data, offsets, raw, OUT)
    write_json(OUT / "status.json", dict(state="complete", images=3000, gt=400, flux_pool=16228,
                                        clean_refs=len(selected), patch_images=len(patch_data), tokens=len(raw),
                                        seconds=time.monotonic()-began))


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        write_json(OUT / "status.json", dict(state="failed", error=repr(error)))
        raise
