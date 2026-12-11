"""Stage G1a: Full-corpus 3090 GPU Duguang Calligraphy OCR + 192-d Glyph Embedding Audit."""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--master-csv", type=Path, default=Path("/root/Workspace/DiT/data_audit/manifests/master.csv"))
    p.add_argument("--cleaned-dir", type=Path, default=Path("/root/Workspace/DiT/data_audit/cleaned_images"))
    p.add_argument("--eval200-csv", type=Path, default=Path("/root/Workspace/DiT/assets/remote96_eval_20261121/eval/eval_test200.csv"))
    p.add_argument("--dit-root", type=Path, default=Path("/root/Workspace/DiT"))
    p.add_argument("--assets", type=Path, default=Path("/root/Workspace/jdj/ocr_duguang/assets"))
    p.add_argument("--out-dir", type=Path, default=Path("/root/Workspace/DiT/data_audit/deep_clean_v2"))
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--workers", type=int, default=16)
    return p.parse_args()


def load_duguang_image(path: str, normalize_raw: bool) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("L")
        if normalize_raw:
            arr = np.asarray(im, dtype=np.float32)
            border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
            if float(np.median(border)) < 128.0:
                arr = 255.0 - arr
            p1, p99 = np.percentile(arr, (1.0, 99.0))
            if p99 > p1 + 5.0:
                arr = np.clip((arr - p1) * (255.0 / (p99 - p1)), 0.0, 255.0)
            im = Image.fromarray(arr.astype(np.uint8), mode="L")
        w, h = im.size
        width = int(np.clip(round(32 * w / max(h, 1)), 16, 320))
        resized = np.asarray(im.resize((width, 32), Image.Resampling.BICUBIC), dtype=np.float32)
    return (resized / 127.5 - 1.0)[None]


class PathDataset(Dataset):
    def __init__(self, items, normalize_raw: bool):
        self.items = items
        self.normalize_raw = normalize_raw

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        idx, path = self.items[i]
        return idx, load_duguang_image(path, self.normalize_raw)


def identity(batch):
    return batch


def forward_with_emb(model, x: torch.Tensor):
    feat = model.cnn_model(x)
    v = model.vitstr
    feat = v.patch_embed.proj(feat)
    b = feat.shape[0]
    feat = feat.flatten(2).transpose(1, 2)
    cls = v.cls_token.expand(b, -1, -1)
    feat = torch.cat([cls, feat], dim=1)
    feat = feat[:, : v.pos_embed.shape[1]] + v.pos_embed[:, : feat.shape[1]]
    for blk in v.blocks:
        feat = blk(feat)
    feat = v.norm(feat)
    return v.head(feat), feat


def inode_sort(items):
    return sorted(items, key=lambda it: (os.stat(it[1]).st_dev, os.stat(it[1]).st_ino))


@torch.inference_mode()
def run_pass(model, items, normalize_raw: bool, batch_size: int, workers: int,
             label_ids: np.ndarray, alt_id_lists, tag: str):
    n = len(items)
    ordered = inode_sort(items)
    top1_id = np.empty(n, dtype=np.int16)
    top1_prob = np.empty(n, dtype=np.float16)
    top2_prob = np.empty(n, dtype=np.float16)
    top5_ids = np.empty((n, 5), dtype=np.int16)
    label_prob = np.zeros(n, dtype=np.float16)
    alt_max_prob = np.zeros(n, dtype=np.float16)
    emb = np.empty((n, 192), dtype=np.float16)
    idx_to_pos = {idx: pos for pos, (idx, _) in enumerate(items)}

    def consume(bucket):
        idxs = [b[0] for b in bucket]
        x = torch.from_numpy(np.stack([b[1] for b in bucket])).cuda(non_blocking=True)
        logits, tokens = forward_with_emb(model, x)
        logits = logits.float()
        ar = torch.arange(len(bucket), device="cuda")
        peak = logits.amax(-1).argmax(-1)
        probs = logits[ar, peak].softmax(-1)
        scores, ids = probs.topk(5, dim=-1)
        e = F.normalize(tokens[ar, peak].float(), dim=-1)

        scores_np = scores.cpu().numpy()
        ids_np = ids.cpu().numpy()
        e_np = e.half().cpu().numpy()

        lbl_t = torch.tensor([int(label_ids[i]) for i in idxs], device="cuda", dtype=torch.long)
        valid_lbl = lbl_t > 0
        lbl_p = torch.zeros(len(bucket), device="cuda", dtype=torch.float32)
        if valid_lbl.any():
            lbl_p[valid_lbl] = probs[ar[valid_lbl], lbl_t[valid_lbl]]
        lbl_p_np = lbl_p.cpu().numpy()

        alt_p_np = lbl_p_np.copy()
        for local_i, global_i in enumerate(idxs):
            alts = alt_id_lists[global_i]
            if alts and (len(alts) > 1 or alts[0] != int(label_ids[global_i])):
                alt_p_np[local_i] = float(probs[local_i, alts].max().item())

        for local_i, global_i in enumerate(idxs):
            pos = idx_to_pos[global_i]
            top1_id[pos] = ids_np[local_i, 0]
            top1_prob[pos] = scores_np[local_i, 0]
            top2_prob[pos] = scores_np[local_i, 1]
            top5_ids[pos] = ids_np[local_i]
            label_prob[pos] = lbl_p_np[local_i]
            alt_max_prob[pos] = alt_p_np[local_i]
            emb[pos] = e_np[local_i]

    t0 = time.time()
    done = 0
    loader = DataLoader(PathDataset(ordered, normalize_raw=normalize_raw),
                        batch_size=128, num_workers=workers, collate_fn=identity, prefetch_factor=2)
    buckets = defaultdict(list)
    for chunk in loader:
        for item in chunk:
            b = buckets[item[1].shape[-1]]
            b.append(item)
            if len(b) >= batch_size:
                consume(b)
                done += len(b)
                b.clear()
                if done % 20000 < batch_size:
                    dt = time.time() - t0
                    print(f"[{tag}] {done}/{n} ({done / max(dt, 1e-3):.1f} img/s)", flush=True)
    for b in buckets.values():
        if b:
            consume(b)
            done += len(b)
    assert done == n, (tag, done, n)
    dt = time.time() - t0
    print(f"[{tag}] DONE {n} in {dt:.1f}s ({n / max(dt, 1e-3):.1f} img/s)", flush=True)
    return dict(top1_id=top1_id, top1_prob=top1_prob, top2_prob=top2_prob, top5_ids=top5_ids,
                label_prob=label_prob, alt_max_prob=alt_max_prob, emb=emb)


@torch.inference_mode()
def run_eval200(model, eval_rows, dit_root: Path):
    buckets = defaultdict(list)
    for i, r in enumerate(eval_rows):
        p = str(dit_root / r["image_path"])
        assert os.path.exists(p), f"Missing eval200 image: {p}"
        arr = load_duguang_image(p, normalize_raw=True)
        buckets[arr.shape[-1]].append((i, arr))
    emb = np.empty((len(eval_rows), 192), dtype=np.float32)
    for b in buckets.values():
        x = torch.from_numpy(np.stack([v[1] for v in b])).cuda()
        logits, tokens = forward_with_emb(model, x)
        ar = torch.arange(len(b), device="cuda")
        peak = logits.float().amax(-1).argmax(-1)
        e = F.normalize(tokens[ar, peak].float(), dim=-1).cpu().numpy()
        for local_i, (idx, _) in enumerate(b):
            emb[idx] = e[local_i]
    return emb


@torch.inference_mode()
def compute_eval_leakage(final_emb, raw_emb, chars, eval_emb, eval_chars):
    n = len(chars)
    ev = torch.from_numpy(eval_emb).cuda()
    eval_char_to_idx = defaultdict(list)
    for j, c in enumerate(eval_chars):
        eval_char_to_idx[c].append(j)
    any_cos = np.full(n, -1.0, dtype=np.float32)
    any_idx = np.full(n, -1, dtype=np.int16)
    same_cos = np.full(n, -1.0, dtype=np.float32)
    same_idx = np.full(n, -1, dtype=np.int16)
    for s in range(0, n, 16384):
        e = min(n, s + 16384)
        ef = torch.from_numpy(final_emb[s:e].astype(np.float32)).cuda()
        er = torch.from_numpy(raw_emb[s:e].astype(np.float32)).cuda()
        sim = torch.maximum(ef @ ev.T, er @ ev.T)
        mx, mi = sim.max(dim=-1)
        any_cos[s:e] = mx.cpu().numpy()
        any_idx[s:e] = mi.cpu().numpy()
        sim_np = sim.cpu().numpy()
        for local_i in range(e - s):
            jlist = eval_char_to_idx.get(chars[s + local_i])
            if jlist:
                sub = sim_np[local_i, jlist]
                k = int(np.argmax(sub))
                same_cos[s + local_i] = float(sub[k])
                same_idx[s + local_i] = jlist[k]
    return any_cos, any_idx, same_cos, same_idx


@torch.inference_mode()
def compute_cell_geometry(final_emb, slots, chars):
    n = len(chars)
    cells = defaultdict(list)
    for i, (sl, ch) in enumerate(zip(slots, chars)):
        cells[(sl, ch)].append(i)
    cell_count = np.ones(n, dtype=np.int32)
    centroid_cos = np.ones(n, dtype=np.float32)
    nn_cos = np.full(n, -1.0, dtype=np.float32)
    nn_idx = np.full(n, -1, dtype=np.int32)
    dup97 = np.zeros(n, dtype=np.int16)
    dup95 = np.zeros(n, dtype=np.int16)
    for idxs in cells.values():
        k = len(idxs)
        idx_arr = np.asarray(idxs, dtype=np.int32)
        cell_count[idx_arr] = k
        if k < 2:
            continue
        E = torch.from_numpy(final_emb[idx_arr].astype(np.float32)).cuda()
        cent = F.normalize(E.mean(dim=0, keepdim=True), dim=-1)
        centroid_cos[idx_arr] = (E @ cent.T).squeeze(-1).cpu().numpy()
        G = E @ E.T
        G.fill_diagonal_(-2.0)
        mx, mi = G.max(dim=-1)
        nn_cos[idx_arr] = mx.cpu().numpy()
        nn_idx[idx_arr] = idx_arr[mi.cpu().numpy()]
        dup97[idx_arr] = (G >= 0.97).sum(dim=-1).cpu().numpy()
        dup95[idx_arr] = (G >= 0.95).sum(dim=-1).cpu().numpy()
    return cell_count, centroid_cos, nn_cos, nn_idx, dup97, dup95


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    sys.path.insert(0, str(args.assets))
    from duguang_model import DuguangOCR

    vocab = [v.strip() for v in (args.assets / "vocab.txt").read_text(encoding="utf-8").splitlines()]
    char_to_id = {v: i + 1 for i, v in enumerate(vocab)}
    id_to_char = ["<blank>"] + vocab
    model = DuguangOCR(vocab_size=len(id_to_char))
    ckpt = torch.load(args.assets / "duguang_ft_ext.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    del ckpt
    model = model.cuda().eval().requires_grad_(False)

    with args.master_csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    print(f"Loaded master.csv: {n} rows", flush=True)

    slots = [r["slot_name"] for r in rows]
    chars_lit = [r["character_literal"] for r in rows]
    label_ids = np.array([char_to_id.get(c, 0) for c in chars_lit], dtype=np.int16)
    alt_id_lists = []
    for r in rows:
        alts = {r["character_literal"], r["character_canonical"]}
        raw_j = r.get("jdj_chars_json", "")
        if raw_j:
            parsed = json.loads(raw_j)
            if isinstance(parsed, list):
                alts.update(str(c) for c in parsed if c)
        alt_id_lists.append([char_to_id[c] for c in alts if c in char_to_id])

    final_items, raw_items, klein_diff_items = [], [], []
    final_is_klein = np.zeros(n, dtype=np.uint8)
    for i, r in enumerate(rows):
        fp = str(args.cleaned_dir / f"{r['img_id']}.png")
        kp = r["cleaned_path"]
        rp = r["raw_scan_path"]
        assert os.path.exists(fp), f"Missing final: {fp}"
        assert os.path.exists(kp), f"Missing klein: {kp}"
        assert os.path.exists(rp), f"Missing raw: {rp}"
        final_items.append((i, fp))
        raw_items.append((i, rp))
        if os.path.realpath(fp) == os.path.realpath(kp):
            final_is_klein[i] = 1
        else:
            klein_diff_items.append((i, kp))

    print(f"Paths OK: final==klein {int(final_is_klein.sum())}, diff {len(klein_diff_items)}", flush=True)
    t_all = time.time()
    res_final = run_pass(model, final_items, False, args.batch, args.workers, label_ids, alt_id_lists, "final")
    res_raw = run_pass(model, raw_items, True, args.batch, args.workers, label_ids, alt_id_lists, "raw_norm")
    res_klein_sub = run_pass(model, klein_diff_items, False, args.batch, args.workers, label_ids, alt_id_lists, "klein_diff")

    res_klein = {k: v.copy() for k, v in res_final.items()}
    diff_idxs = np.array([idx for idx, _ in klein_diff_items], dtype=np.int32)
    for k in res_klein:
        res_klein[k][diff_idxs] = res_klein_sub[k]

    e_raw = res_raw["emb"].astype(np.float32)
    e_fin = res_final["emb"].astype(np.float32)
    e_kln = res_klein["emb"].astype(np.float32)
    cos_raw_final = (e_raw * e_fin).sum(axis=-1).astype(np.float32)
    cos_raw_klein = (e_raw * e_kln).sum(axis=-1).astype(np.float32)
    cos_klein_final = (e_kln * e_fin).sum(axis=-1).astype(np.float32)

    with args.eval200_csv.open(encoding="utf-8-sig", newline="") as f:
        eval_rows = list(csv.DictReader(f))
    eval_chars = [r["character"] for r in eval_rows]
    eval_ids = [r["img_id"] for r in eval_rows]
    eval_emb = run_eval200(model, eval_rows, args.dit_root)
    eval_any_cos, eval_any_idx, eval_same_cos, eval_same_idx = compute_eval_leakage(
        res_final["emb"], res_raw["emb"], chars_lit, eval_emb, eval_chars
    )
    cell_count, cell_centroid_cos, cell_nn_cos, cell_nn_idx, cell_dup97, cell_dup95 = compute_cell_geometry(
        res_final["emb"], slots, chars_lit
    )

    out_npz = args.out_dir / "g1a_duguang_audit.npz"
    np.savez(
        out_npz,
        img_id=np.array([r["img_id"] for r in rows], dtype="U32"),
        label_id=label_ids, final_is_klein=final_is_klein,
        final_top1_id=res_final["top1_id"], final_top1_prob=res_final["top1_prob"],
        final_top2_prob=res_final["top2_prob"], final_top5_ids=res_final["top5_ids"],
        final_label_prob=res_final["label_prob"], final_alt_max_prob=res_final["alt_max_prob"],
        final_emb=res_final["emb"],
        raw_top1_id=res_raw["top1_id"], raw_top1_prob=res_raw["top1_prob"],
        raw_top2_prob=res_raw["top2_prob"], raw_top5_ids=res_raw["top5_ids"],
        raw_label_prob=res_raw["label_prob"], raw_alt_max_prob=res_raw["alt_max_prob"],
        raw_emb=res_raw["emb"],
        klein_top1_id=res_klein["top1_id"], klein_top1_prob=res_klein["top1_prob"],
        klein_top2_prob=res_klein["top2_prob"], klein_top5_ids=res_klein["top5_ids"],
        klein_label_prob=res_klein["label_prob"], klein_alt_max_prob=res_klein["alt_max_prob"],
        cos_raw_final=cos_raw_final, cos_raw_klein=cos_raw_klein, cos_klein_final=cos_klein_final,
        eval_any_cos=eval_any_cos, eval_any_idx=eval_any_idx,
        eval_same_cos=eval_same_cos, eval_same_idx=eval_same_idx,
        eval_ids=np.array(eval_ids, dtype="U32"), eval_chars=np.array(eval_chars, dtype="U8"),
        cell_count=cell_count, cell_centroid_cos=cell_centroid_cos,
        cell_nn_cos=cell_nn_cos, cell_nn_idx=cell_nn_idx, cell_dup97=cell_dup97, cell_dup95=cell_dup95,
    )

    in_vocab = label_ids > 0
    f_top1 = res_final["top1_id"] == label_ids
    f_top5 = (res_final["top5_ids"] == label_ids[:, None]).any(axis=-1)
    r_top1 = res_raw["top1_id"] == label_ids
    k_top1 = res_klein["top1_id"] == label_ids
    f_margin = res_final["top1_prob"].astype(np.float32) - res_final["top2_prob"].astype(np.float32)
    f_suspect = in_vocab & (~f_top5) & (res_final["top1_prob"] >= 0.90) & (f_margin >= 0.50)
    r_margin = res_raw["top1_prob"].astype(np.float32) - res_raw["top2_prob"].astype(np.float32)
    r_suspect = in_vocab & (~(res_raw["top5_ids"] == label_ids[:, None]).any(axis=-1)) & (res_raw["top1_prob"] >= 0.90) & (r_margin >= 0.50)

    by_slot = {}
    for sl in sorted(set(slots)):
        m = np.array([s == sl for s in slots])
        iv = m & in_vocab
        by_slot[sl] = dict(
            total=int(m.sum()), in_vocab=int(iv.sum()),
            final_top1_rate=round(float(f_top1[iv].mean()), 4),
            raw_top1_rate=round(float(r_top1[iv].mean()), 4),
            klein_top1_rate=round(float(k_top1[iv].mean()), 4),
            final_suspect=int(f_suspect[m].sum()),
            raw_suspect=int(r_suspect[m].sum()),
            both_suspect=int((f_suspect & r_suspect & m).sum()),
            klein_corrupt_semantic=int((iv & r_top1 & (~k_top1) & (res_raw["label_prob"] >= 0.70) & (res_klein["label_prob"] < 0.20)).sum()),
            mean_cos_raw_final=round(float(cos_raw_final[m].mean()), 4),
            mean_cos_raw_klein=round(float(cos_raw_klein[m].mean()), 4),
        )

    summary = dict(
        total=n, in_vocab=int(in_vocab.sum()), out_of_vocab=int((~in_vocab).sum()),
        elapsed_seconds=round(time.time() - t_all, 2),
        final_top1_match=int((in_vocab & f_top1).sum()),
        final_top5_match=int((in_vocab & f_top5).sum()),
        raw_top1_match=int((in_vocab & r_top1).sum()),
        klein_top1_match=int((in_vocab & k_top1).sum()),
        final_high_conf_suspect=int(f_suspect.sum()),
        raw_high_conf_suspect=int(r_suspect.sum()),
        both_high_conf_suspect=int((f_suspect & r_suspect).sum()),
        raw_ok_klein_corrupt=int((in_vocab & r_top1 & (~k_top1) & (res_raw["label_prob"] >= 0.70) & (res_klein["label_prob"] < 0.20)).sum()),
        raw_ok_final_corrupt=int((in_vocab & r_top1 & (~f_top1) & (res_raw["label_prob"] >= 0.70) & (res_final["label_prob"] < 0.20)).sum()),
        cos_raw_final_lt_080=int((cos_raw_final < 0.80).sum()),
        cos_raw_klein_lt_080=int((cos_raw_klein < 0.80).sum()),
        eval_same_cos_ge_095=int((eval_same_cos >= 0.95).sum()),
        eval_same_cos_ge_092=int((eval_same_cos >= 0.92).sum()),
        eval_any_cos_ge_095=int((eval_any_cos >= 0.95).sum()),
        cell_dup97_rows=int((cell_dup97 > 0).sum()),
        cell_dup95_rows=int((cell_dup95 > 0).sum()),
        by_slot=by_slot,
    )
    out_json = args.out_dir / "g1a_duguang_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
