"""CLI entry: python -m tools.vae.s10_cali_bw <command> ...

Commands:
  prepare   build split + image/latent caches under --data-dir
  p0        calligraphy Taylor calibration + structured prune -> p0_pruned_init.pt
  train     run one stage (p1|p2|p3) or 'all'
  eval      roundtrip metrics for a checkpoint on val/test split
  baseline  original SD decoder metrics on the same split
  bench     256x256 decode latency comparison
  export    write final deliverable package
  run       prepare -> p0 -> p1 -> p2 -> p3 -> eval -> export (serial)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def _common(ap):
    ap.add_argument("--data-dir", default="experiments/s10_cali_bw/data")
    ap.add_argument("--output", default="experiments/s10_cali_bw")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261115)


def cmd_prepare(a):
    from . import data as D
    from .train import Cache  # noqa: F401  (ensures package import order)
    data_root = Path(a.data_root)
    out = Path(a.data_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = D.load_rows(a.csv, data_root)
    print(f"[prepare] {len(rows)} rows validated", flush=True)

    D.build_image_cache(rows, out, workers=a.workers)

    images = np.memmap(out / "images_u8.bin", np.uint8, "r",
                       shape=(len(rows), D.SIZE, D.SIZE))
    inv_check = D._check_inverted(rows, images)
    print(f"[prepare] is_inverted sanity: {inv_check}", flush=True)
    if inv_check.get("consistent") is False:
        raise RuntimeError("is_inverted flag inconsistent with pixels")

    hashes = np.memmap(out / "img_hash.bin", np.uint8, "r",
                       shape=(len(rows), 16))
    excl = set()
    for csv_path in (a.exclude_csv or []):
        import csv as _csv
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            for r in _csv.DictReader(f):
                excl.add(int(r["img_id"]))
        print(f"[prepare] exclude {csv_path}: {len(excl)} ids so far",
              flush=True)

    split = D.make_split(rows, images, hashes, excl, seed=a.seed,
                         val_n=a.val_n, test_n=a.test_n)
    print(f"[prepare] split train={split['n_train']} val={split['n_val']} "
          f"test={split['n_test']} shortfall={split['val_shortfall']}",
          flush=True)

    D.build_latent_cache(rows, images, out, a.vae_path, device=a.device,
                         batch=a.enc_batch)
    D.write_meta(rows, split, out, a.vae_path, a.csv)

    # split.json consumed by Cache: indices + summary
    idx = {k: np.flatnonzero(split["split"] == v).tolist()
           for k, v in (("train_idx", 0), ("val_idx", 1), ("test_idx", 2))}
    summary = {k: v for k, v in split.items() if k != "split"}
    summary.update(idx)
    (out / "split.json").write_text(json.dumps(summary), encoding="utf-8")
    np.savez(out / "split_idx.npz",
             train=split["split"] == 0, val=split["split"] == 1,
             test=split["split"] == 2)
    print(f"[prepare] done -> {out}", flush=True)


def cmd_p0(a):
    from .train import Cache, run_p0
    cache = Cache(a.data_dir, a.device)
    run_p0(cache, a.vae_path, Path(a.output) / "checkpoints", a.device,
           calib_per_script=a.calib_per_script, seed=a.seed, bs=a.bs)


def cmd_train(a):
    from .train import Cache, run_stage, evaluate
    cache = Cache(a.data_dir, a.device)
    out = Path(a.output)
    stages = ["p1", "p2", "p3"] if a.stage == "all" else [a.stage]
    init = a.init
    for st in stages:
        import lpips  # ensure weights present before long run
        def _eval_fn(student, _c=cache):
            lp = lpips.LPIPS(net="alex", verbose=False).to(a.device).eval()
            for p in lp.parameters():
                p.requires_grad_(False)
            idx = np.flatnonzero(_c.meta["split"] == 1)
            if len(idx) > 2048:
                idx = idx[np.linspace(0, len(idx) - 1, 2048).astype(int)]
            m = evaluate(student, _c, idx, lp, a.device, bs=16, max_n=2048)
            del lp
            torch.cuda.empty_cache()
            return m
        final = run_stage(cache, st, init, out, device=a.device,
                          effective_batch=a.effective_batch,
                          microbatch=a.microbatch, seed=a.seed,
                          resume=not a.no_resume, max_updates=a.max_updates,
                          eval_fn=_eval_fn)
        init = str(final)


def cmd_eval(a):
    from .evalx import eval_roundtrip, eval_baseline_sd
    from .train import Cache
    cache = Cache(a.data_dir, a.device)
    if a.command == "baseline":
        m = eval_baseline_sd(cache, a.vae_path, a.device, split=a.split,
                             max_n=a.max_n, out_json=a.out_json)
        print(json.dumps(m, ensure_ascii=False))
        return
    m = eval_roundtrip(cache, a.ckpt, a.device, split=a.split,
                       max_n=a.max_n, out_json=a.out_json, tag=a.tag)
    print(json.dumps({k: v for k, v in m.items() if k != "per_script"},
                     ensure_ascii=False))
    print(json.dumps(m.get("per_script", {}), ensure_ascii=False))


def cmd_bench(a):
    from .evalx import bench_speed
    from .train import Cache
    cache = Cache(a.data_dir, a.device)
    res = bench_speed(cache, a.ckpt, a.vae_path, a.device, n=a.n)
    print(json.dumps(res, indent=2))
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out_json, "a") as f:
            f.write(json.dumps(res) + "\n")


def cmd_export(a):
    from .evalx import export_final
    from .train import Cache
    cache = Cache(a.data_dir, a.device)
    export_final(cache, a.ckpt, Path(a.output) / "export", a.device)


def cmd_run(a):
    """Serial pipeline: prepare -> p0 -> p1 -> p2 -> p3 -> eval -> export."""
    class NS: pass
    ns = NS()
    for k in ("data_root", "csv", "vae_path", "data_dir", "output", "device",
              "seed", "workers", "val_n", "test_n", "enc_batch",
              "exclude_csv", "calib_per_script", "bs", "effective_batch",
              "microbatch", "max_updates", "no_resume", "ckpt", "split",
              "max_n", "out_json", "tag", "n", "init", "stage"):
        setattr(ns, k, getattr(a, k, None))
    ns.command = "prepare"
    cmd_prepare(ns)
    ns = NS()
    for k in ("data_dir", "output", "device", "seed", "vae_path",
              "calib_per_script", "bs"):
        setattr(ns, k, getattr(a, k))
    cmd_p0(ns)
    ns2 = NS()
    for k in ("data_dir", "output", "device", "seed", "effective_batch",
              "microbatch", "max_updates", "no_resume", "stage", "init"):
        setattr(ns2, k, getattr(a, k))
    ns2.stage = "all"
    ns2.init = str(Path(a.output) / "checkpoints" / "p0_pruned_init.pt")
    ns2.no_resume = False
    cmd_train(ns2)
    # eval each stage final on val
    from .train import Cache
    from .evalx import eval_roundtrip, export_final
    cache = Cache(a.data_dir, a.device)
    eval_json = Path(a.output) / "eval" / "roundtrip.jsonl"
    for st in ("p1", "p2", "p3"):
        ck = Path(a.output) / "checkpoints" / f"{st}_final.pt"
        if ck.exists():
            eval_roundtrip(cache, ck, a.device, split="val", max_n=a.max_n,
                           out_json=eval_json, tag=st)
    export_final(cache, Path(a.output) / "checkpoints" / "p3_final.pt",
                 Path(a.output) / "export", a.device)


def main():
    ap = argparse.ArgumentParser(prog="tools.vae.s10_cali_bw")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare")
    _common(p)
    p.add_argument("--data-root", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--vae-path", required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--val-n", type=int, default=4096)
    p.add_argument("--test-n", type=int, default=4096)
    p.add_argument("--enc-batch", type=int, default=64)
    p.add_argument("--exclude-csv", action="append", default=[])

    for name in ("p0", "train", "eval", "baseline", "bench", "export"):
        p = sub.add_parser(name)
        _common(p)
        p.add_argument("--vae-path",
                       default="pretrained_models/sd-vae-ft-ema")
    p0 = sub.choices["p0"]
    p0.add_argument("--calib-per-script", type=int, default=32)
    p0.add_argument("--bs", type=int, default=4)

    tr = sub.choices["train"]
    tr.add_argument("--stage", default="all",
                    choices=["p1", "p2", "p3", "all"])
    tr.add_argument("--init", required=True)
    tr.add_argument("--effective-batch", type=int, default=64)
    tr.add_argument("--microbatch", type=int, default=0)
    tr.add_argument("--max-updates", type=int, default=0)
    tr.add_argument("--no-resume", action="store_true")

    for name in ("eval", "baseline"):
        sp = sub.choices[name]
        sp.add_argument("--ckpt", default="")
        sp.add_argument("--split", default="val", choices=["val", "test"])
        sp.add_argument("--max-n", type=int, default=4096)
        sp.add_argument("--out-json", default="")
        sp.add_argument("--tag", default="")

    b = sub.choices["bench"]
    b.add_argument("--ckpt", required=True)
    b.add_argument("--n", type=int, default=64)
    b.add_argument("--out-json", default="")

    e = sub.choices["export"]
    e.add_argument("--ckpt", required=True)

    r = sub.add_parser("run")
    _common(r)
    r.add_argument("--data-root", required=True)
    r.add_argument("--csv", required=True)
    r.add_argument("--vae-path", default="pretrained_models/sd-vae-ft-ema")
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("--val-n", type=int, default=4096)
    r.add_argument("--test-n", type=int, default=4096)
    r.add_argument("--enc-batch", type=int, default=64)
    r.add_argument("--exclude-csv", action="append", default=[])
    r.add_argument("--calib-per-script", type=int, default=32)
    r.add_argument("--bs", type=int, default=4)
    r.add_argument("--effective-batch", type=int, default=64)
    r.add_argument("--microbatch", type=int, default=0)
    r.add_argument("--max-updates", type=int, default=0)
    r.add_argument("--init", default="")
    r.add_argument("--max-n", type=int, default=4096)
    r.add_argument("--out-json", default="")
    r.add_argument("--tag", default="")
    r.add_argument("--stage", default="all")
    r.add_argument("--no-resume", action="store_true")
    r.add_argument("--n", type=int, default=64)
    r.add_argument("--split", default="val")
    r.add_argument("--ckpt", default="")

    a = ap.parse_args()
    a.microbatch = getattr(a, "microbatch", 0) or None
    a.max_updates = getattr(a, "max_updates", 0) or None
    fn = cmd_eval if a.command in ("eval", "baseline") else \
        globals()[f"cmd_{a.command}"]
    fn(a)


if __name__ == "__main__":
    main()
