"""Distill Qwen3-VL pair judgments to all rows with group-disjoint 5-fold CV."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--audit-root", type=Path, default=Path("/root/Workspace/DiT/data_audit"))
    p.add_argument("--v2-dir", type=Path, default=Path("/root/Workspace/DiT/data_audit/deep_clean_v2"))
    p.add_argument("--vlm-npz", type=Path, nargs="+", required=True)
    p.add_argument("--out-prefix", type=Path, default=Path("/root/Workspace/DiT/data_audit/deep_clean_v2/g3c_surrogate"))
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--seed", type=int, default=20261205)
    return p.parse_args()


class ResBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width), nn.SiLU(), nn.Dropout(0.10), nn.Linear(width, width),
            nn.LayerNorm(width), nn.SiLU(), nn.Dropout(0.10), nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.net(x)


class SurrogateNet(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.proj = nn.Linear(d_in, 256)
        self.b1 = ResBlock(256)
        self.b2 = ResBlock(256)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 5))

    def forward(self, x):
        return self.head(self.b2(self.b1(self.proj(x))))


def load_features(audit_root, v2_dir):
    with (audit_root / "manifests/master.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    p1 = np.load(audit_root / "quality_statistics/p1_features.npz", allow_pickle=False)
    p5 = np.load(audit_root / "quality_statistics/p5_final_features.npz", allow_pickle=False)
    g1 = np.load(v2_dir / "g1a_duguang_audit.npz", allow_pickle=False)
    g2a = np.load(v2_dir / "g2a_lpips_audit.npz", allow_pickle=False)
    g2b = np.load(v2_dir / "g2b_s4_audit.npz", allow_pickle=False)
    cohorts = np.load(v2_dir / "g3a_cohort_masks.npz", allow_pickle=False)

    assert np.array_equal(p1["img_ids"], p5["img_ids"])
    assert np.array_equal(g1["img_id"], p5["img_ids"])
    assert np.array_equal(g2a["img_id"], p5["img_ids"])
    assert np.array_equal(g2b["img_id"], p5["img_ids"])

    parts = [
        p1["features"], p5["features"],
        g1["final_emb"].astype(np.float32), g1["raw_emb"].astype(np.float32),
        g1["cos_raw_final"][:, None], g1["cos_raw_klein"][:, None],
        g1["cell_count"][:, None].astype(np.float32),
        g1["cell_centroid_cos"][:, None], g1["cell_nn_cos"][:, None],
        g1["cell_dup97"][:, None].astype(np.float32), g1["cell_dup95"][:, None].astype(np.float32),
        g2a["lpips_rk_min"][:, None], g2a["lpips_rf_min"][:, None],
        g2a["raw_dark_bg"][:, None].astype(np.float32), g2a["raw_red_frac"][:, None],
        g2a["grad_ratio_kr"][:, None], g2a["grad_ratio_fr"][:, None],
        g2a["ink_delta_kr"][:, None], g2a["ink_delta_fr"][:, None],
        g2b["s4_loss_cond"][:, None], g2b["s4_loss_null"][:, None],
        g2b["s4_writer_gain"][:, None], g2b["s4_fm_z"][:, None],
        g2b["s4_fm_z_detrend"][:, None], g2b["s4_writer_z"][:, None],
        cohorts["lpips_rk_z"][:, None], cohorts["lpips_rf_z"][:, None],
    ]

    slots = np.array([r["slot_name"] for r in rows])
    actions = np.array([r["repair_history"].split(":", 1)[0] for r in rows])
    for values in (slots, actions):
        for value in sorted(set(values)):
            parts.append((values == value)[:, None].astype(np.float32))

    x = np.concatenate(parts, axis=1).astype(np.float32)
    assert np.isfinite(x).all(), "Non-finite surrogate feature"
    clean_weight = np.where(cohorts["stratified_clean_bulk"] > 0, 12.0, 1.0).astype(np.float32)
    return rows, x, clean_weight


def load_vlm_labels(paths, n):
    by_row = {}
    axis_names = None
    for path in paths:
        z = np.load(path, allow_pickle=False)
        names = tuple(str(v) for v in z["axis_names"])
        if axis_names is None:
            axis_names = names
        assert names == axis_names, (path, names, axis_names)
        for row_idx, score in zip(z["row_idx"], z["scores"]):
            row_idx = int(row_idx)
            assert 0 <= row_idx < n
            by_row[row_idx] = score.astype(np.float32)
    row_idx = np.array(sorted(by_row), dtype=np.int32)
    y = np.stack([by_row[int(i)] for i in row_idx]).astype(np.float32)
    assert np.isfinite(y).all(), "Non-finite VLM target"
    return row_idx, y, list(axis_names)


def grouped_folds(groups, n_folds, seed):
    uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(uniq)), -counts))
    group_fold = np.empty(len(uniq), dtype=np.int8)
    loads = np.zeros(n_folds, dtype=np.int64)
    for group_idx in order:
        fold = int(loads.argmin())
        group_fold[group_idx] = fold
        loads[fold] += counts[group_idx]
    return group_fold[inv]


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 0 else float("nan")


def rank_pearson(a, b):
    return pearson(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))


def roc_auc(y, score):
    y = y.astype(np.int32)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = np.empty(len(y), dtype=np.float64)
    ranks[np.argsort(score)] = np.arange(1, len(y) + 1)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def axis_metrics(y, pred, name):
    result = {
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "pearson": pearson(y, pred),
        "spearman": rank_pearson(y, pred),
    }
    if name in {"D_logodds", "B_logodds", "P_logodds"}:
        result["auc_defect"] = roc_auc(y > 0, pred)
    elif name == "U_logodds":
        result["auc_raw_unusable"] = roc_auc(y < 0, pred)
    else:
        result["auc_grade_ge_4"] = roc_auc(y >= 4.0, pred)
    return result


@torch.inference_mode()
def predict(model, x, batch=4096):
    model.eval()
    out = []
    for start in range(0, len(x), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(x[start:start + batch]).float())
    return torch.cat(out).cpu().numpy()


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "CUDA required"
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rows, x, sample_weight = load_features(args.audit_root, args.v2_dir)
    label_idx, y, axis_names = load_vlm_labels(args.vlm_npz, len(rows))
    assert y.shape[1] == len(axis_names) == 5
    groups = np.array([rows[int(i)]["source_group_id"] for i in label_idx])
    folds = grouped_folds(groups, 5, args.seed)

    device = torch.device("cuda")
    x_all = torch.from_numpy(x).to(device)
    x_lab = x_all[label_idx]
    y_all = torch.from_numpy(y).to(device)
    weight_all = torch.from_numpy(sample_weight[label_idx]).to(device)
    oof = np.empty_like(y)
    ensemble = np.zeros((len(rows), y.shape[1]), dtype=np.float32)
    fold_summaries = []
    started = time.time()

    for fold in range(5):
        torch.manual_seed(args.seed + fold)
        tr = torch.from_numpy(np.where(folds != fold)[0]).to(device)
        va = torch.from_numpy(np.where(folds == fold)[0]).to(device)
        x_mean = x_lab[tr].mean(0)
        x_std = x_lab[tr].std(0, unbiased=False).clamp_min(1e-6)
        y_mean = y_all[tr].mean(0)
        y_std = y_all[tr].std(0, unbiased=False).clamp_min(1e-6)
        xtr = (x_lab[tr] - x_mean) / x_std
        xva = (x_lab[va] - x_mean) / x_std
        ytr = (y_all[tr] - y_mean) / y_std
        yva = (y_all[va] - y_mean) / y_std
        wtr = weight_all[tr]

        model = SurrogateNet(x.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4, fused=True)
        best_loss = float("inf")
        best_state = None
        stale = 0
        for epoch in range(args.epochs):
            model.train()
            order = torch.randperm(len(xtr), device=device)
            loss_sum = torch.zeros((), device=device)
            for start in range(0, len(xtr), args.batch):
                pos = order[start:start + args.batch]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(xtr[pos])
                    loss_per_row = F.smooth_l1_loss(pred, ytr[pos], reduction="none").mean(1)
                    loss = (loss_per_row * wtr[pos]).sum() / wtr[pos].sum()
                loss.backward()
                optimizer.step()
                loss_sum += loss.detach() * len(pos)
            model.eval()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                val_pred = model(xva)
                val_loss = F.smooth_l1_loss(val_pred, yva, reduction="none").mean(1)
                val_loss = val_loss.mean()
            val_value = float(val_loss)
            if val_value < best_loss - 1e-4:
                best_loss = val_value
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if epoch % 5 == 0 or epoch + 1 == args.epochs:
                print(f"[G3c] fold={fold} epoch={epoch} train={float(loss_sum / len(xtr)):.5f} val={val_value:.5f}", flush=True)
            if stale >= 8:
                break

        assert best_state is not None
        model.load_state_dict(best_state)
        x_all_norm = (x_all - x_mean) / x_std
        pred_all_z = predict(model, x_all_norm)
        pred_all = pred_all_z * y_std.cpu().numpy() + y_mean.cpu().numpy()
        pred_va_z = predict(model, xva)
        pred_va = pred_va_z * y_std.cpu().numpy() + y_mean.cpu().numpy()
        oof[va.cpu().numpy()] = pred_va
        ensemble += pred_all / 5.0
        metrics = {name: axis_metrics(y[va.cpu().numpy(), j], pred_va[:, j], name) for j, name in enumerate(axis_names)}
        fold_summaries.append({"fold": fold, "best_val_loss": best_loss, "epochs_run": epoch + 1, "metrics": metrics})
        print(f"[G3c] fold={fold} done metrics={json.dumps(metrics, ensure_ascii=False)}", flush=True)
        del model, optimizer, x_all_norm, xtr, xva, ytr, yva
        torch.cuda.empty_cache()

    labeled_mask = np.zeros(len(rows), dtype=np.uint8)
    labeled_mask[label_idx] = 1
    payload = dict(
        row_idx=np.arange(len(rows), dtype=np.int32),
        img_id=np.array([r["img_id"] for r in rows], dtype="U32"),
        axis_names=np.array(axis_names, dtype="U16"),
        scores=ensemble.astype(np.float32),
        labeled_mask=labeled_mask,
        labeled_row_idx=label_idx,
        oof_scores=oof.astype(np.float32),
        fold_ids=folds.astype(np.int8),
    )
    np.savez(str(args.out_prefix) + ".npz", **payload)
    summary = dict(
        total=len(rows), labeled=len(label_idx), feature_dim=x.shape[1], folds=5,
        axes=axis_names, fold_metrics=fold_summaries,
        oof_metrics={name: axis_metrics(y[:, j], oof[:, j], name) for j, name in enumerate(axis_names)},
        elapsed_seconds=round(time.time() - started, 2),
    )
    Path(str(args.out_prefix) + ".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("G3c SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
