"""Stage G1b: Full-corpus 3090 CUDA PP-OCRv5 Server Audit (literal + OpenCC t2s + multi-char detection)."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch  # preload CUDA/cuDNN libs before onnxruntime
import onnxruntime as ort
from opencc import OpenCC


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--master-csv", type=Path, default=Path("/root/Workspace/DiT/data_audit/manifests/master.csv"))
    p.add_argument("--cleaned-dir", type=Path, default=Path("/root/Workspace/DiT/data_audit/cleaned_images"))
    p.add_argument("--g1a-npz", type=Path, default=Path("/root/Workspace/DiT/data_audit/deep_clean_v2/g1a_duguang_audit.npz"))
    p.add_argument("--model", type=Path, default=Path("/root/Workspace/jdj/ocr_secondary/assets/ch_PP-OCRv5_rec_server.onnx"))
    p.add_argument("--out-dir", type=Path, default=Path("/root/Workspace/DiT/data_audit/deep_clean_v2"))
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--workers", type=int, default=16)
    return p.parse_args()


def load_ppv5_tensor(item):
    idx, path, normalize_raw = item
    with Image.open(path) as im:
        if normalize_raw:
            g = np.asarray(im.convert("L"), dtype=np.float32)
            border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
            if float(np.median(border)) < 128.0:
                g = 255.0 - g
            p1, p99 = np.percentile(g, (1.0, 99.0))
            if p99 > p1 + 5.0:
                g = np.clip((g - p1) * (255.0 / (p99 - p1)), 0.0, 255.0)
            rgb = Image.fromarray(g.astype(np.uint8), mode="L").convert("RGB")
        else:
            rgb = im.convert("RGB")
        w = min(320, max(1, math.ceil(48 * rgb.width / max(rgb.height, 1))))
        rgb = rgb.resize((w, 48), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32)[:, :, ::-1].transpose(2, 0, 1) / 127.5 - 1.0
        padded = np.zeros((3, 48, 320), dtype=np.float32)
        padded[:, :, :w] = arr
    return idx, padded


def decode_ctc(output: np.ndarray, chars):
    indices = output.argmax(-1)
    probs = output.max(-1)
    out_text, out_conf = [], []
    for ids, ps in zip(indices, probs):
        text, scores, prev = [], [], -1
        for i, p in zip(ids, ps):
            if i != 0 and i != prev:
                text.append(chars[i])
                scores.append(float(p))
            prev = i
        out_text.append("".join(text)[:15])
        out_conf.append(float(np.mean(scores)) if scores else 0.0)
    return out_text, out_conf


def run_pass(session, input_name, chars, items, batch_size: int, workers: int, tag: str):
    n = len(items)
    ordered = sorted(items, key=lambda it: (os.stat(it[1]).st_dev, os.stat(it[1]).st_ino))
    texts = {}
    confs = {}
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        buf_idx, buf_x = [], []
        for idx, arr in pool.map(load_ppv5_tensor, ordered, chunksize=32):
            buf_idx.append(idx)
            buf_x.append(arr)
            if len(buf_x) == batch_size:
                out = session.run(None, {input_name: np.stack(buf_x)})[0]
                ts, cs = decode_ctc(out, chars)
                for i, t, c in zip(buf_idx, ts, cs):
                    texts[i] = t
                    confs[i] = c
                done += len(buf_x)
                buf_idx.clear()
                buf_x.clear()
                if done % 20000 < batch_size:
                    dt = time.time() - t0
                    print(f"[{tag}] {done}/{n} ({done / max(dt, 1e-3):.1f} img/s)", flush=True)
        if buf_x:
            out = session.run(None, {input_name: np.stack(buf_x)})[0]
            ts, cs = decode_ctc(out, chars)
            for i, t, c in zip(buf_idx, ts, cs):
                texts[i] = t
                confs[i] = c
            done += len(buf_x)
    assert done == n, (tag, done, n)
    dt = time.time() - t0
    print(f"[{tag}] DONE {n} in {dt:.1f}s ({n / max(dt, 1e-3):.1f} img/s)", flush=True)
    return texts, confs


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(args.model),
        sess_options=opts,
        providers=[("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider"],
    )
    assert session.get_providers()[0] == "CUDAExecutionProvider", session.get_providers()
    meta = session.get_modelmeta().custom_metadata_map
    assert "character" in meta, list(meta)
    chars = ["<blank>"] + meta["character"].splitlines() + [" "]
    input_name = session.get_inputs()[0].name
    t2s = OpenCC("t2s").convert

    with args.master_csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    print(f"PP-OCRv5 CUDA ready ({len(chars)} classes), loaded {n} rows", flush=True)

    final_items, raw_items, klein_diff_items = [], [], []
    final_is_klein = np.zeros(n, dtype=np.uint8)
    for i, r in enumerate(rows):
        fp = str(args.cleaned_dir / f"{r['img_id']}.png")
        kp = r["cleaned_path"]
        rp = r["raw_scan_path"]
        assert os.path.exists(fp) and os.path.exists(kp) and os.path.exists(rp)
        final_items.append((i, fp, False))
        raw_items.append((i, rp, True))
        if os.path.realpath(fp) == os.path.realpath(kp):
            final_is_klein[i] = 1
        else:
            klein_diff_items.append((i, kp, False))

    t0 = time.time()
    fin_t, fin_c = run_pass(session, input_name, chars, final_items, args.batch, args.workers, "ppv5_final")
    raw_t, raw_c = run_pass(session, input_name, chars, raw_items, args.batch, args.workers, "ppv5_raw")
    kln_t_sub, kln_c_sub = run_pass(session, input_name, chars, klein_diff_items, args.batch, args.workers, "ppv5_klein")

    final_text = np.array([fin_t[i] for i in range(n)], dtype="U16")
    final_conf = np.array([fin_c[i] for i in range(n)], dtype=np.float16)
    raw_text = np.array([raw_t[i] for i in range(n)], dtype="U16")
    raw_conf = np.array([raw_c[i] for i in range(n)], dtype=np.float16)
    klein_text = final_text.copy()
    klein_conf = final_conf.copy()
    for i in kln_t_sub:
        klein_text[i] = kln_t_sub[i]
        klein_conf[i] = kln_c_sub[i]

    def eval_matches(texts):
        lit_m = np.zeros(n, dtype=np.uint8)
        t2s_m = np.zeros(n, dtype=np.uint8)
        alt_m = np.zeros(n, dtype=np.uint8)
        slen = np.zeros(n, dtype=np.uint8)
        for i, (r, txt) in enumerate(zip(rows, texts)):
            s = str(txt).strip()
            slen[i] = min(len(s), 255)
            if not s:
                continue
            lit = r["character_literal"]
            s_t2s = t2s(s)
            if s == lit:
                lit_m[i] = 1
                t2s_m[i] = 1
                alt_m[i] = 1
                continue
            if s_t2s == t2s(lit):
                t2s_m[i] = 1
                alt_m[i] = 1
                continue
            alts = {lit, r["character_canonical"]}
            if r.get("jdj_chars_json"):
                parsed = json.loads(r["jdj_chars_json"])
                if isinstance(parsed, list):
                    alts.update(str(c) for c in parsed if c)
            if s_t2s in {t2s(a) for a in alts if a}:
                alt_m[i] = 1
        return lit_m, t2s_m, alt_m, slen

    f_lit, f_t2s, f_alt, f_len = eval_matches(final_text)
    r_lit, r_t2s, r_alt, r_len = eval_matches(raw_text)
    k_lit, k_t2s, k_alt, k_len = eval_matches(klein_text)

    out_npz = args.out_dir / "g1b_ppocrv5_audit.npz"
    np.savez(
        out_npz,
        img_id=np.array([r["img_id"] for r in rows], dtype="U32"),
        final_text=final_text, final_conf=final_conf, final_len=f_len,
        final_lit_match=f_lit, final_t2s_match=f_t2s, final_alt_t2s_match=f_alt,
        raw_text=raw_text, raw_conf=raw_conf, raw_len=r_len,
        raw_lit_match=r_lit, raw_t2s_match=r_t2s, raw_alt_t2s_match=r_alt,
        klein_text=klein_text, klein_conf=klein_conf, klein_len=k_len,
        klein_lit_match=k_lit, klein_t2s_match=k_t2s, klein_alt_t2s_match=k_alt,
    )

    slots = np.array([r["slot_name"] for r in rows])
    by_slot = {}
    for sl in sorted(set(slots)):
        m = slots == sl
        by_slot[sl] = dict(
            total=int(m.sum()),
            final_lit_rate=round(float(f_lit[m].mean()), 4),
            final_t2s_rate=round(float(f_t2s[m].mean()), 4),
            raw_t2s_rate=round(float(r_t2s[m].mean()), 4),
            klein_t2s_rate=round(float(k_t2s[m].mean()), 4),
            final_simp_trad_only=int(((f_t2s == 1) & (f_lit == 0) & m).sum()),
            final_multichar=int(((f_len >= 2) & (final_conf >= 0.70) & m).sum()),
            raw_multichar=int(((r_len >= 2) & (raw_conf >= 0.70) & m).sum()),
        )

    summary = dict(
        total=n,
        elapsed_seconds=round(time.time() - t0, 1),
        final_lit_rate=round(float(f_lit.mean()), 4),
        final_t2s_rate=round(float(f_t2s.mean()), 4),
        final_alt_t2s_rate=round(float(f_alt.mean()), 4),
        raw_t2s_rate=round(float(r_t2s.mean()), 4),
        klein_t2s_rate=round(float(k_t2s.mean()), 4),
        final_simp_trad_only=int(((f_t2s == 1) & (f_lit == 0)).sum()),
        final_multichar_conf70=int(((f_len >= 2) & (final_conf >= 0.70)).sum()),
        raw_multichar_conf70=int(((r_len >= 2) & (raw_conf >= 0.70)).sum()),
        final_empty=int((f_len == 0).sum()),
        by_slot=by_slot,
    )
    (args.out_dir / "g1b_ppocrv5_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "by_slot"}, ensure_ascii=False, indent=2), flush=True)
    print(f"SAVED {out_npz} ({out_npz.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
