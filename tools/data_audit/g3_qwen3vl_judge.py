"""Stage G3: 3090 GPU Qwen3-VL-8B Calibrated Multi-Image Visual/Aesthetic & Fidelity Judge.

Uses native multi-image input + defect-first binary log-odds (logit(Y)-logit(N)) + strict 1-5 grade Q
to eliminate VLM ceiling compression. Purely visual/aesthetic — ZERO OCR, works on cursive (怀素_草) too.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

PROMPT_PAIR = (
    "You are a strict Chinese calligraphy quality inspector comparing Image 1 (polarity-normalized RAW scan) "
    "with Image 2 (CLEANED candidate). Judge PURELY visually (do NOT do OCR; cursive script is normal). "
    "Answer strictly Y (yes) or N (no) for each check, then grade Q:\n"
    "D: Did Image 2 distort Image 1 by adding fake/extra strokes, erasing thin strokes, merging strokes, or altering glyph shape? (Y/N)\n"
    "B: Does Image 2 have framing/cleanliness defects (stroke cut off at border, neighbor-char bleed, multiple characters, heavy specks, or dirty border)? (Y/N)\n"
    "P: Does Image 2 have poor visual/aesthetic quality (blurry, severe erosion/holes, plastic AI smoothing, or ugly blobs)? (Y/N)\n"
    "U: Is Image 1 (RAW) a clear, complete single character usable as a clean restoration source? (Y/N)\n"
    "Q: Strict visual/aesthetic grade of Image 2: 1=corrupt/unusable, 2=defective, 3=ordinary/acceptable, 4=good clean brushwork, 5=museum-grade crisp masterpiece.\n"
    "Reply strictly: D<Y/N> B<Y/N> P<Y/N> U<Y/N> Q<1-5>"
)

PROMPT_TRIO = (
    "You are a strict Chinese calligraphy curator choosing the better cleaned training image.\n"
    "Image 1 = RAW scan reference; Image 2 = Candidate 1 (deterministic raw restoration); Image 3 = Candidate 2 (current training image).\n"
    "Judge PURELY visually (ignore OCR; cursive is normal) on faithfulness to Image 1 + crisp natural brushwork + clean white background.\n"
    "W: 1=Image 2 is better, 2=Image 3 is better, 3=Both equally good, 4=Both unusable/corrupt (damaged, multi-char, severe cutoff, or fake strokes).\n"
    "Q: Strict visual/aesthetic grade of the winning image (1=unusable, 2=defective, 3=ordinary, 4=good, 5=museum-grade).\n"
    "Reply strictly: W<1-4> Q<1-5>"
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["pair", "trio"], required=True)
    p.add_argument("--model", type=Path, default=Path("/root/Workspace/models/Qwen3-VL-8B-Instruct"))
    p.add_argument("--master-csv", type=Path, default=Path("/root/Workspace/DiT/data_audit/manifests/master.csv"))
    p.add_argument("--cleaned-dir", type=Path, default=Path("/root/Workspace/DiT/data_audit/cleaned_images"))
    p.add_argument("--cand1-dir", type=Path, default=None)
    p.add_argument("--indices-npy", type=Path, required=True)
    p.add_argument("--out-npz", type=Path, required=True)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--save-every", type=int, default=2000)
    return p.parse_args()


def norm_raw_pil(raw_path: str, size: int) -> Image.Image:
    im = cv2.imread(raw_path, cv2.IMREAD_UNCHANGED)
    assert im is not None, f"Failed reading {raw_path}"
    if im.ndim == 3 and im.shape[2] >= 3:
        g = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        g = (im[:, :, 0] if im.ndim == 3 else im).astype(np.float32)
    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    if float(np.median(border)) < 128.0:
        g = 255.0 - g
    p1, p99 = np.percentile(g, (1.0, 99.0))
    if p99 > p1 + 5.0:
        g = np.clip((g - p1) * (255.0 / (p99 - p1)), 0.0, 255.0)
    g = g.astype(np.uint8)
    h, w = g.shape
    scale = (size * 0.90) / max(h, w, 1)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    rs = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    canvas = np.full((size, size), 255, dtype=np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = rs
    return Image.fromarray(canvas, mode="L").convert("RGB")


def load_clean_pil(path: str, size: int) -> Image.Image:
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    assert g is not None, f"Failed reading {path}"
    if g.shape != (size, size):
        g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
    return Image.fromarray(g, mode="L").convert("RGB")


class JudgeDataset(Dataset):
    def __init__(self, items, mode: str, size: int):
        self.items, self.mode, self.size = items, mode, size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        pos, ridx, raw_p, right_p, c1_p = self.items[i]
        if self.mode == "pair":
            return pos, ridx, [norm_raw_pil(raw_p, self.size), load_clean_pil(right_p, self.size)]
        return pos, ridx, [norm_raw_pil(raw_p, self.size), load_clean_pil(c1_p, self.size), load_clean_pil(right_p, self.size)]


def identity(b):
    return b


@torch.inference_mode()
def score_batch(model, proc, prompt_text: str, img_lists, axes_spec, tok_sets):
    flat_imgs = [im for pair in img_lists for im in pair]
    inp = proc(text=[prompt_text] * len(img_lists), images=flat_imgs, return_tensors="pt", padding=True)
    inp = {k: v.cuda(non_blocking=True) for k, v in inp.items()}
    out = model(**inp, use_cache=True)
    pkv = out.past_key_values
    attn_mask = inp["attention_mask"]
    cols, extra_probs, cur_ids = [], None, None
    for step_i, (sep_ids, kind) in enumerate(axes_spec):
        if step_i > 0:
            sep = torch.tensor(sep_ids, device="cuda").unsqueeze(0).expand(len(img_lists), -1)
            step_ids = torch.cat([cur_ids, sep], dim=1)
            attn_mask = torch.cat([attn_mask, torch.ones_like(step_ids)], dim=1)
            past_len = pkv.get_seq_length()
            cache_pos = torch.arange(past_len, past_len + step_ids.shape[1], device="cuda", dtype=torch.long)
            out = model(
                input_ids=step_ids, attention_mask=attn_mask,
                past_key_values=pkv, cache_position=cache_pos, use_cache=True,
            )
            pkv = out.past_key_values
        tids = tok_sets[kind]
        logits = out.logits[:, -1, tids].float()
        if kind == "yn":
            cols.append((logits[:, 0] - logits[:, 1]).cpu().numpy())
        elif kind == "d5":
            p = logits.softmax(-1)
            vals = torch.arange(1, 6, device="cuda", dtype=torch.float32)
            cols.append((p * vals).sum(-1).cpu().numpy())
        else:
            p = logits.softmax(-1)
            vals = torch.arange(1, 5, device="cuda", dtype=torch.float32)
            cols.append((p * vals).sum(-1).cpu().numpy())
            extra_probs = p.cpu().numpy()
        cur_ids = torch.tensor(tids, device="cuda")[logits.argmax(-1)].unsqueeze(1)
    return np.stack(cols, axis=1), extra_probs


def main():
    args = parse_args()
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA required"
    torch.set_num_threads(4)

    with args.master_csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    sel_idxs = np.load(args.indices_npy).astype(np.int32)
    m = len(sel_idxs)

    proc = AutoProcessor.from_pretrained(str(args.model))
    tok = proc.tokenizer
    tok_sets = {
        "yn": [tok.encode("Y", add_special_tokens=False)[-1], tok.encode("N", add_special_tokens=False)[-1]],
        "d4": [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(1, 5)],
        "d5": [tok.encode(str(d), add_special_tokens=False)[-1] for d in range(1, 6)],
    }
    if args.mode == "pair":
        axis_names = ["D_logodds", "B_logodds", "P_logodds", "U_logodds", "Q_grade"]
        axes_spec = [
            (None, "yn"),
            (tok.encode(" B", add_special_tokens=False), "yn"),
            (tok.encode(" P", add_special_tokens=False), "yn"),
            (tok.encode(" U", add_special_tokens=False), "yn"),
            (tok.encode(" Q", add_special_tokens=False), "d5"),
        ]
        content = [
            {"type": "text", "text": "Image 1 (RAW):"}, {"type": "image"},
            {"type": "text", "text": "Image 2 (CLEANED):"}, {"type": "image"},
            {"type": "text", "text": PROMPT_PAIR},
        ]
        lead = "D"
    else:
        axis_names = ["W_exp", "Q_grade"]
        axes_spec = [(None, "d4"), (tok.encode(" Q", add_special_tokens=False), "d5")]
        content = [
            {"type": "text", "text": "Image 1 (RAW):"}, {"type": "image"},
            {"type": "text", "text": "Image 2 (Cand 1 - raw restoration):"}, {"type": "image"},
            {"type": "text", "text": "Image 3 (Cand 2 - AI cleaned):"}, {"type": "image"},
            {"type": "text", "text": PROMPT_TRIO},
        ]
        lead = "W"

    prompt_text = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True) + lead

    ckpt_path = args.out_npz.with_suffix(".ckpt.npz")
    scores = np.zeros((m, len(axis_names)), dtype=np.float32)
    done_mask = np.zeros(m, dtype=np.uint8)
    w_probs = np.zeros((m, 4), dtype=np.float32) if args.mode == "trio" else None
    if ckpt_path.exists():
        ck = np.load(ckpt_path)
        if len(ck["done_mask"]) == m:
            scores[:] = ck["scores"]
            done_mask[:] = ck["done_mask"]
            if w_probs is not None and "w_probs" in ck:
                w_probs[:] = ck["w_probs"]
            print(f"[G3 {args.mode}] Resumed {int(done_mask.sum())}/{m}", flush=True)

    pending_items = []
    for pos, ridx in enumerate(sel_idxs):
        if done_mask[pos]:
            continue
        r = rows[int(ridx)]
        right_p = str(args.cleaned_dir / f"{r['img_id']}.png")
        c1_p = str(args.cand1_dir / f"{r['img_id']}.png") if args.cand1_dir is not None else ""
        pending_items.append((pos, int(ridx), r["raw_scan_path"], right_p, c1_p))

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.model), dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    ).eval()
    print(f"[G3 {args.mode}] model={args.model.name}, total={m}, pending={len(pending_items)}, bs={args.batch}, sz={args.img_size}", flush=True)

    loader = DataLoader(JudgeDataset(pending_items, args.mode, args.img_size),
                        batch_size=args.batch, num_workers=args.workers,
                        collate_fn=identity, prefetch_factor=2)
    t0, ran = time.time(), 0
    for batch in loader:
        poss = [b[0] for b in batch]
        img_lists = [b[2] for b in batch]
        sc, wp = score_batch(model, proc, prompt_text, img_lists, axes_spec, tok_sets)
        scores[poss] = sc
        done_mask[poss] = 1
        if w_probs is not None and wp is not None:
            w_probs[poss] = wp
        ran += len(batch)
        if ran % args.save_every < args.batch or ran == len(pending_items):
            dt = time.time() - t0
            total_done = int(done_mask.sum())
            cur_mean = scores[done_mask == 1].mean(axis=0).round(3).tolist()
            print(f"[G3 {args.mode}] {total_done}/{m} ({ran / max(dt, 1e-3):.1f} img/s) mean={cur_mean}", flush=True)
            tmp_ck = dict(scores=scores, done_mask=done_mask)
            if w_probs is not None:
                tmp_ck["w_probs"] = w_probs
            np.savez(ckpt_path, **tmp_ck)

    assert int(done_mask.sum()) == m, (int(done_mask.sum()), m)
    payload = dict(
        row_idx=sel_idxs,
        img_id=np.array([rows[int(i)]["img_id"] for i in sel_idxs], dtype="U32"),
        axis_names=np.array(axis_names, dtype="U16"),
        scores=scores,
    )
    if w_probs is not None:
        payload["w_probs"] = w_probs
        payload["w_pred"] = (w_probs.argmax(axis=1) + 1).astype(np.uint8)
    np.savez(args.out_npz, **payload)
    if ckpt_path.exists():
        ckpt_path.unlink()

    summary = dict(
        mode=args.mode, model=args.model.name, n=m, elapsed_seconds=round(time.time() - t0, 2),
        img_per_sec=round(ran / max(time.time() - t0, 1e-3), 2),
        axis_names=axis_names,
        mean=[round(float(x), 4) for x in scores.mean(axis=0)],
        std=[round(float(x), 4) for x in scores.std(axis=0)],
        p10=[round(float(x), 4) for x in np.percentile(scores, 10, axis=0)],
        p50=[round(float(x), 4) for x in np.percentile(scores, 50, axis=0)],
        p90=[round(float(x), 4) for x in np.percentile(scores, 90, axis=0)],
    )
    if w_probs is not None:
        wp = payload["w_pred"]
        summary["winner_counts"] = {str(k): int((wp == k).sum()) for k in range(1, 5)}
    args.out_npz.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("G3 SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
