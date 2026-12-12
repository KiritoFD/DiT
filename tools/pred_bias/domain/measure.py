"""Audit frozen Fsoft against hard fields of each identical generated input."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label
import torch

from tools.fsoft_distill.model import FSoftUNet, decode_fields
from tools.geometry_memmap.fields import build_fields


OUT = Path("runs/pred_bias_1212/domain")
CHECKPOINT = Path("runs/kg_s4_agile/fsoft_structure_v2/latest.pt")


def components(masks):
    return np.array([label(mask, structure=np.ones((3, 3)))[1] for mask in masks])


def measure(rows, model):
    inputs, references = [], []
    for row in rows:
        with Image.open(OUT / row["path"]) as src:
            gray = src.resize((128, 128), Image.Resampling.BILINEAR).convert("L")
        x = np.asarray(gray, dtype=np.float32) / 255
        fields, reason, _ = build_fields(x)
        assert not reason, (row, reason)
        inputs.append(x)
        references.append(fields)
    target = np.stack(references)
    x = torch.from_numpy(np.stack(inputs))[:, None].to("cuda", memory_format=torch.channels_last)
    x.requires_grad_(True)
    output = decode_fields(model(x))
    # Sum independent image means so each gradient is on the single-image scale.
    grad = []
    for k in range(5):
        loss = output[:, k].mean((1, 2)).sum()
        dx = torch.autograd.grad(loss, x, retain_graph=k < 4)[0]
        grad.append(dx.abs().mean((1, 2, 3)))
    grad = torch.stack(grad, dim=1).cpu().numpy()
    pred = output.detach().cpu().numpy()
    assert np.isfinite(pred).all() and np.isfinite(grad).all() and (grad > 0).all()
    skeleton = target[:, 1] > .5
    counts = components(skeleton)
    metrics = {}
    for threshold in (128, 96):
        estimate = (pred[:, 1] * 255).astype(np.uint8) >= threshold
        cc = components(estimate)
        tp = int((estimate & skeleton).sum())
        n = int(estimate.sum())
        metrics[str(threshold)] = dict(predicted=n, intersection=tp,
                                       f1=2 * tp / (n + int(skeleton.sum())),
                                       components=int(cc.sum()), more_components=int((cc > counts).sum()))
    # Double-angle vectors are unoriented tangents. Compare only on the hard skeleton.
    u, v = target[:, 2][skeleton], target[:, 3][skeleton]
    p, q = pred[:, 2][skeleton], pred[:, 3][skeleton]
    weights = np.hypot(u, v)
    angle = np.degrees(np.arctan2(np.abs(u * q - v * p), u * p + v * q)) * .5
    angle[np.hypot(p, q) == 0] = 90
    return dict(n=len(rows), target=int(skeleton.sum()), components=int(counts.sum()), thresholds=metrics,
                orientation_weighted_mae_deg=float(np.average(angle, weights=weights)),
                gradient_abs_mean=grad.mean(0).tolist(), gradient_abs_min_over_images=grad.min(0).tolist())


def main():
    info = json.loads((OUT / "samples.json").read_text())
    rows = info.pop("rows")
    assert len(rows) == 64 and len(set(r["path"] for r in rows)) == 64
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    assert ck["step"] == 10906
    model = FSoftUNet(base_channels=ck["config"]["base_channels"])
    model.load_state_dict(ck["model"], strict=True)
    model.eval().requires_grad_(False).to("cuda", memory_format=torch.channels_last)
    glyphs = "書其可人月者得作"
    writers = [1, 4, 5, 7]
    result = dict(generation=info, fsoft=str(CHECKPOINT), fsoft_step=ck["step"],
                  channels=["I", "S", "U", "V", "D"], writers=writers, glyphs=glyphs, seed_start=121201)
    for stage in ("final", "t03"):
        batch = [row for row in rows if row["stage"] == stage]
        assert [(r["char"], r["seed"], r["writer"]) for r in batch] == [
            (c, 121201 + i, w) for i, c in enumerate(glyphs) for w in writers]
        result[stage] = measure(batch, model)
    result["measure_peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    record = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    (OUT / "results.json").write_text(record + "\n")
    print(record)


if __name__ == "__main__":
    main()
