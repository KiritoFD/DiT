"""P0 offline ranking gate for the Huizong/cursive specialized losses."""

import csv
import io
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .losses import (
    build_static_guide,
    cursive_losses,
    huizong_kai_losses,
    ink_to_tensor,
    slender_continuity_loss,
    slender_width_metric,
)

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/125"
ARMS = ["100k", "env103", "env110", "pair103", "pair110"]


def _unzip(path: Path, destination: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        archive.extractall(destination)


def _image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def _pairwise_accuracy(good: list[float], bad: list[float]) -> float:
    if not good or not bad:
        return float("nan")
    return float(np.mean([float(g < b) for g in good for b in bad]))


def _auc(good: list[float], bad: list[float]) -> float:
    if not good or not bad:
        return float("nan")
    return float(np.mean([float(g < b) for g in good for b in bad]))


def main() -> None:
    output = DOC / "assets/metrics/p0_offline_gate_20261205.json"
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        train = temp / "train"
        _unzip(DOC / "assets/huizong_train_panel.zip", train)
        manifest = json.loads((train / "manifest.json").read_text(encoding="utf-8"))

        train_records = []
        for row in manifest:
            iid = str(row["img_id"])
            source = ink_to_tensor(_image(train / "source" / f"{iid}.png"))
            restored = ink_to_tensor(_image(train / "restored_v2" / f"{iid}.png"))
            early = ink_to_tensor(_image(train / "early_klein" / f"{iid}.png"))
            current = ink_to_tensor(_image(train / "target" / f"{iid}.png"))
            source_guide = build_static_guide(source)
            restored_guide = build_static_guide(restored)
            values = {}
            for name, image in (("source", source), ("restored_v2", restored), ("early_klein", early), ("current_target", current)):
                values[name] = {
                    "k1_continuity": float(slender_continuity_loss(image, source_guide)),
                    "k2_width_ratio": float(slender_width_metric(image)),
                }
            train_records.append({"img_id": row["img_id"], "character": row["character"], **values})

        good_k1 = [r["restored_v2"]["k1_continuity"] for r in train_records]
        bad_k1 = [r["early_klein"]["k1_continuity"] for r in train_records] + [r["current_target"]["k1_continuity"] for r in train_records]
        good_k2 = [r["restored_v2"]["k2_width_ratio"] for r in train_records]
        bad_k2 = [r["early_klein"]["k2_width_ratio"] for r in train_records] + [r["current_target"]["k2_width_ratio"] for r in train_records]
        train_gate = {
            "k1_within_row_accuracy": float(np.mean([
                r["restored_v2"]["k1_continuity"] < r["early_klein"]["k1_continuity"]
                and r["restored_v2"]["k1_continuity"] < r["current_target"]["k1_continuity"]
                for r in train_records
            ])),
            "k2_within_row_accuracy": float(np.mean([
                r["restored_v2"]["k2_width_ratio"] < r["early_klein"]["k2_width_ratio"]
                and r["restored_v2"]["k2_width_ratio"] < r["current_target"]["k2_width_ratio"]
                for r in train_records
            ])),
        }
        combined = []
        for r in train_records:
            names = ["source", "restored_v2", "early_klein", "current_target"]
            values = np.asarray([[r[name]["k1_continuity"], r[name]["k2_width_ratio"]] for name in names])
            ranks = np.argsort(np.argsort(values, axis=0), axis=0)
            score = ranks[:, 0] + 0.5 * ranks[:, 1]
            combined.extend((score[1] < score[2], score[1] < score[3]))
        train_gate["k1_k2_rank_within_row_accuracy"] = float(np.mean(combined))

        eval_root = temp / "eval"
        eval_root.mkdir()
        for arm in ARMS:
            _unzip(DOC / f"assets/huizong_eval_{arm}.zip", eval_root / arm)
        source_rows = list(csv.DictReader((ROOT / "assets/new8_20261115/eval/eval_test200.csv").open(encoding="utf-8-sig")))
        selected = [(index, row) for index, row in enumerate(source_rows) if row["calligrapher"] == "宋徽宗"]
        eval_records = []
        for index, row in selected:
            gt = ink_to_tensor(_image(eval_root / "100k" / f"gt{index}.png"))
            guide = build_static_guide(gt)
            record = {"idx": index, "img_id": int(row["img_id"]), "script": row["script"], "character": row["character"], "arms": {}}
            for arm in ARMS:
                pred = ink_to_tensor(_image(eval_root / arm / f"g{index}.png"))
                if row["script"] == "楷":
                    record["arms"][arm] = {
                        "k1": float(slender_continuity_loss(pred, guide)),
                        "k2": float(slender_width_metric(pred)),
                    }
                else:
                    rhythm, flow, speckle = cursive_losses(pred, guide)
                    record["arms"][arm] = {"c1": float(rhythm), "c2_flow": float(flow), "c2_speckle": float(speckle)}
            eval_records.append(record)

        # Exploratory label: top-half mean rank of SSIM/Ink-IoU within each script.
        for script in ("楷", "草"):
            rows = [r for r in eval_records if r["script"] == script]
            for arm in ARMS:
                batch = {int(r["img_id"]): r for r in csv.DictReader((eval_root / arm / "eval_stdskel_batch.csv").open(encoding="utf-8-sig"))}
                quality = {r["img_id"]: 0.5 * float(batch[r["img_id"]]["ssim"]) + 0.5 * float(batch[r["img_id"]]["ink_iou"]) for r in rows}
                ordered = sorted(quality, key=quality.get)
                half = len(ordered) // 2
                for r in rows:
                    r.setdefault("proxy_label", {})[arm] = "good" if r["img_id"] in ordered[half:] else "bad"

        eval_auc = {}
        for script, loss_names in (("楷", ("k1", "k2")), ("草", ("c1", "c2_flow", "c2_speckle"))):
            rows = [r for r in eval_records if r["script"] == script]
            for arm in ARMS:
                for loss_name in loss_names:
                    good = [r["arms"][arm][loss_name] for r in rows if r["proxy_label"][arm] == "good"]
                    bad = [r["arms"][arm][loss_name] for r in rows if r["proxy_label"][arm] == "bad"]
                    eval_auc[f"{script}_{arm}_{loss_name}"] = _auc(good, bad)

        # Cursive gate: rank-combine C1 rhythm with a smaller C2 clean/flow term.
        cursive_rows = [r for r in eval_records if r["script"] == "草"]
        cursive_rank_auc = {}
        for arm in ARMS:
            c1 = np.asarray([r["arms"][arm]["c1"] for r in cursive_rows])
            c2 = np.asarray([r["arms"][arm]["c2_flow"] + r["arms"][arm]["c2_speckle"] for r in cursive_rows])
            score = np.argsort(np.argsort(c1)) + 0.5 * np.argsort(np.argsort(c2))
            good = [score[i] for i, r in enumerate(cursive_rows) if r["proxy_label"][arm] == "good"]
            bad = [score[i] for i, r in enumerate(cursive_rows) if r["proxy_label"][arm] == "bad"]
            cursive_rank_auc[arm] = _auc(good, bad)

        gate_pass = (
            train_gate["k1_within_row_accuracy"] > 0.90
            and train_gate["k2_within_row_accuracy"] > 0.90
            and train_gate["k1_k2_rank_within_row_accuracy"] > 0.90
            and cursive_rank_auc["pair110"] > 0.90
        )
        report = {
            "gate": "train_pairwise_source_restored_vs_early_current",
            "threshold": 0.90,
            "train": train_records,
            "train_gate": train_gate,
            "eval_records": eval_records,
            "eval_proxy_auc": eval_auc,
            "cursive_rank_auc": cursive_rank_auc,
            "gate_pass": gate_pass,
            "limitations": [
                "Nine training rows are a targeted visual sample, not a random population estimate.",
                "Eval proxy labels reuse SSIM/Ink-IoU and are exploratory, not human ground truth.",
                "Passing P0 only permits a short diagnostic arm; it does not prove aesthetic improvement.",
            ],
        }
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"train_gate": train_gate, "cursive_rank_auc": cursive_rank_auc, "gate_pass": gate_pass, "eval_proxy_auc": eval_auc}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
