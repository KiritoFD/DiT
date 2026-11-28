"""Local CUDA OCR and ink-masked DINOv2 patch extraction."""
import importlib.util
import json

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from tools.ocr_style_eval.duguang_eval import load_image


def load_ocr(assets):
    vocab = (assets / "vocab.txt").read_text(encoding="utf-8").splitlines()
    ids = {x.strip(): i + 1 for i, x in enumerate(vocab)}
    spec = importlib.util.spec_from_file_location("archived_duguang", assets / "duguang_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.DuguangOCR(vocab_size=len(vocab) + 1)
    model.load_state_dict(torch.load(assets / "duguang_ft_ext.pt", map_location="cpu", weights_only=False)["model"])
    return model.cuda().eval().requires_grad_(False), ids


@torch.inference_mode()
def ocr(records, assets, bank):
    model, vocab = load_ocr(assets)
    state = {}

    def capture(_model, args):
        # Global mean of normalized spatial tokens immediately before the classifier.
        state["feature"] = args[0][:, 1:].float().mean(dim=1)

    hook = model.vitstr.head.register_forward_pre_hook(capture)
    keys = {tuple(x): i for i, x in enumerate(json.loads((bank / "glyph_keys.json").read_text(encoding="utf-8")))}
    masks = np.load(bank / "eval_glyph.npy", mmap_mode="r")
    std_features = {}
    needed = sorted({(r["script_id"], r["character"]) for r in records if r["group"] != "flux_ref"})
    for first in range(0, len(needed), 64):
        batch = needed[first:first + 64]
        inputs = []
        for k in batch:
            gray = Image.fromarray(255 - masks[keys[k], 0])
            inputs.append(np.asarray(gray.resize((32, 32), Image.Resampling.BICUBIC), dtype=np.float32) / 127.5 - 1)
        model(torch.from_numpy(np.stack(inputs))[:, None].cuda())
        std_features.update(zip(batch, state["feature"].cpu()))
    for first in range(0, len(records), 64):
        rs = records[first:first + 64]
        x = torch.stack([load_image(r["path"]) for r in rs]).cuda()
        logits = model(x).float()
        peak = logits.max(-1).values.argmax(-1)
        lp = F.log_softmax(logits[torch.arange(len(rs), device="cuda"), peak], dim=-1)
        entropy = (-(lp.exp() * lp).sum(-1)).tolist()
        top = lp.topk(5).indices.tolist()
        target = [vocab.get(r["character"], 0) for r in rs]
        nll = (-lp[torch.arange(len(rs), device="cuda"), torch.tensor(target, device="cuda")]).tolist()
        features = state["feature"].cpu()
        for i, r in enumerate(rs):
            idx = target[i]
            v = std_features.get((r["script_id"], r["character"])) if r["group"] != "flux_ref" else None
            yield dict(ocr_nll=nll[i] if idx else None, ocr_entropy=entropy[i],
                       ocr_top1=int(top[i][0] == idx) if idx else None,
                       ocr_top5=int(idx in top[i]) if idx else None,
                       std_feat_cos=float(F.cosine_similarity(features[i], v, dim=0)) if v is not None else None)
        if first % 2048 == 0:
            print(f"OCR {min(first + 64, len(records))}/{len(records)}", flush=True)
    hook.remove()


def foreground(path, normalize=False):
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L"))
        rgb = np.asarray(im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
    inv = 255 - gray
    threshold, _ = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    b = (inv >= np.clip(threshold, 64, 192)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 16
    keep[0] = False
    clean = keep[labels].astype(np.uint8)
    if normalize:
        core = cv2.erode(clean, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        if not core.any():
            core = clean > 0
        bg = cv2.dilate(clean, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) == 0
        if core.any() and bg.any():
            lo, hi = np.percentile(gray[core], 5), np.percentile(gray[bg], 90)
            if hi - lo >= 16:
                normalized = np.rint(np.clip((gray.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
                rgb = np.asarray(Image.fromarray(normalized).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR))
    mask = cv2.resize(clean.astype(np.float32), (224, 224), interpolation=cv2.INTER_AREA)
    return rgb, mask.reshape(16, 14, 16, 14).mean(axis=(1, 3)).ravel() > .15


@torch.inference_mode()
def patch_projections(records, normalize=False):
    from tools.ocr_style_eval.dino_local import load_teacher

    model = load_teacher().cuda()
    mean = torch.tensor([.485, .456, .406], device="cuda")[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device="cuda")[None, :, None, None]
    directions = np.random.default_rng(1123).normal(size=(384, 256))
    directions /= np.linalg.norm(directions, axis=0)
    directions = torch.tensor(directions, device="cuda", dtype=torch.float32)
    for first in range(0, len(records), 24):
        pairs = [foreground(r["path"], normalize) for r in records[first:first + 24]]
        pixels, masks = zip(*pairs)
        x = torch.from_numpy(np.stack(pixels)).cuda().permute(0, 3, 1, 2).float() / 255
        patch = model((x - mean) / std).last_hidden_state[:, 1:]
        mask = torch.from_numpy(np.stack(masks)).cuda()
        points = (patch[mask] @ directions).cpu().numpy()
        lengths = np.sum(masks, axis=1)
        yield from np.split(points, np.cumsum(lengths)[:-1])
        if first % 600 == 0:
            print(f"DINO {min(first + 24, len(records))}/{len(records)}", flush=True)

