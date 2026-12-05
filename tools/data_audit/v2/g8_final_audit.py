"""Independent acceptance audit and final report for the v2 cleaning delivery."""
import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/root/Workspace/DiT")
from tools.data_audit.export.common import IDENTITY_FIELDS, read_rows


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--audit-root", type=Path, default=Path("/root/Workspace/DiT/data_audit"))
    p.add_argument("--train-csv", type=Path, default=Path("/root/Workspace/DiT/assets/flux-full/train.csv"))
    p.add_argument("--workers", type=int, default=16)
    return p.parse_args()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_image(task):
    row, expected_dir = task
    path = Path(row["image_path"])
    assert path.parent.name == expected_dir, (row["img_id"], path)
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert image is not None and image.shape == (256, 256), (row["img_id"], path)
    assert os.path.samefile(path, row["selected_source_path"]), (row["img_id"], path, row["selected_source_path"])
    return row["img_id"]


def validate_stroke_bank(audit_root, gold_ids):
    root = audit_root / "stroke_bank"
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    total = 0
    for scale_dir in sorted(p for p in root.glob("s*") if p.is_dir()):
        scale = int(scale_dir.name[1:])
        rows = read_csv(scale_dir / "index.csv")
        assert len(rows) == summary["scales"][str(scale)]["patches"]
        seen = 0
        for shard_path in sorted(scale_dir.glob("shard_*.npz")):
            with np.load(shard_path, allow_pickle=False) as z:
                assert z["patches"].shape[1:] == (scale, scale)
                assert z["patches"].dtype == np.uint8
                assert len(z["img_id"]) == len(z["patches"])
                assert set(map(str, z["img_id"])) <= gold_ids
                seen += len(z["img_id"])
        assert seen == len(rows), (scale, seen, len(rows))
        total += seen
    assert total == summary["total_patches"]
    return summary


def validate_defect_bank(audit_root):
    root = audit_root / "defect_bank"
    rows = read_csv(root / "index.csv")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert len(rows) == summary["rows"]
    for row in rows:
        assert (root / "patches" / row["defect_patch"]).is_file()
        if row["correct_patch"]:
            assert (root / "patches" / row["correct_patch"]).is_file()
    return summary


def write_report(path, summary, by_slot, top_flags):
    lines = [
        "# 书法生成数据 v2 最终验收报告", "",
        "> 本报告仅基于 3090 上实际生成的 v2 清单、图像、银行资产与 latent；未访问 4090。", "",
        "## 交付规模", "",
        "| 等级 | 行数 | 用途 |", "|---|---:|---|",
        f"| Gold | {summary['tier_counts']['Gold']} | 高质量后训练 / StrokeBank |",
        f"| Silver | {summary['tier_counts']['Silver']} | 主模型训练 |",
        f"| Bronze | {summary['tier_counts']['Bronze']} | 隔离，不进入 clean |",
        f"| Reject | {summary['tier_counts']['Reject']} | 不参与训练 |", "",
        f"Clean 合计 **{summary['clean_rows']}** 行；覆盖 {summary['characters']} 个字符、{summary['clean_cells']} 个书家×书体×字符格，"
        f"其中 {summary['clean_singleton_cells']} 个单例格。全量审计仍覆盖 {summary['cells']} 个格、{summary['singleton_cells']} 个单例格。", "",
        "## 分槽分布", "", "| 槽位 | Gold | Silver | Bronze | Reject |", "|---|---:|---:|---:|---:|",
    ]
    for slot, counts in by_slot.items():
        lines.append(f"| {slot} | {counts['Gold']} | {counts['Silver']} | {counts['Bronze']} | {counts['Reject']} |")
    lines += ["", "## 质检与资产", "",
              f"- 直接 Qwen3-VL 判定 {summary['direct_vlm_rows']} 行；分组 surrogate 补充 {summary['surrogate_only_rows']} 行。",
              f"- Restoration v2 在全量审计中选中 {summary['selected_restoration_v2']} 行，其中进入 clean {summary['clean_selected_restoration_v2']} 行。",
              f"- eval200 同字感知近似 holdout {summary['eval200_holdout_rows']} 行；近重复候选 {summary['near_duplicate_review_rows']} 行（不自动排除）。",
              f"- StrokeBank {summary['stroke_bank']['total_patches']} patches；DefectBank {summary['defect_bank']['rows']} 行，"
              f"其中成对 {summary['defect_bank']['paired_rows']} 行。",
              f"- Latent v2 {summary['latents']['shards']} shards / {summary['latents']['rows']} 行；"
              f"重编码 {summary['latents']['encoded_rows']}，复用 {summary['latents']['reused_original_rows']}。", "",
              "## 主要保留/隔离原因", "", "| Flag | 行数 |", "|---|---:|"]
    for flag, count in top_flags:
        lines.append(f"| {flag or '(empty)'} | {count} |")
    lines += ["", "## 声明边界", "",
              "- Gold 只来自直接 VLM 高等级且通过来源、风险、eval 与书风门槛的样本，没有为凑目标数量降标。",
              "- 11,214 行旧 flux 样本缺少作品 ID，继续隔离；不得把数据集名或 pair_id 当作作品身份。",
              "- surrogate 指标是排序与保守分层信号，不单独确认字形或艺术真实性；低置信风险保留 Bronze。",
              "- 所有图像保持 256×256；原图、现役 flux-full 与 v1 latent 未覆盖。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    root = args.audit_root
    manifests = root / "manifests_v2"
    v2_summary = json.loads((manifests / "v2_summary.json").read_text(encoding="utf-8"))
    master = read_csv(manifests / "master_v2.csv")
    clean = read_csv(manifests / "clean.csv")
    source = {int(r["img_id"]): r for r in read_rows(args.train_csv)}
    assert len(master) == len(source) == 124486
    assert len({r["img_id"] for r in master}) == len(master)
    counts = Counter(r["v2_quality_tier"] for r in master)
    assert sum(counts.values()) == len(master)
    assert {r["img_id"] for r in clean} == {r["img_id"] for r in master if r["v2_quality_tier"] in {"Gold", "Silver"}}
    assert len(clean) == counts["Gold"] + counts["Silver"]

    for row in master:
        img_id = int(row["img_id"])
        original = source[img_id]
        for key in IDENTITY_FIELDS:
            assert row[key] == original[key], (img_id, key)
        assert row["eval200_id_overlap"] == "0", (img_id, "eval overlap")
        if row["v2_quality_tier"] in {"Gold", "Silver"}:
            assert "EVAL200_NEAR_DUPLICATE_HOLDOUT" not in row["v2_quality_flags"]
        if row["v2_quality_tier"] == "Gold":
            assert row["qc_score_source"] == "qwen3vl_direct"
            assert float(row["effective_q_grade"]) >= v2_summary["gold_grade_threshold"]
            assert not row["v2_quality_flags"]

    expected_images = {f"{r['img_id']}.png" for r in clean}
    actual_images = {p.name for p in (root / "cleaned_images_v2").glob("*.png")}
    assert actual_images == expected_images, (len(actual_images), len(expected_images))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        checked = list(pool.map(check_image, [(r, "cleaned_images_v2") for r in clean]))
    assert len(checked) == len(clean)

    gold_ids = {r["img_id"] for r in master if r["v2_quality_tier"] == "Gold"}
    stroke = validate_stroke_bank(root, gold_ids)
    defect = validate_defect_bank(root)

    sys.path.insert(0, str(Path(__file__).parent))
    from g7_latents_v2 import verify_cpu
    verify_cpu()
    latent_summary = json.loads((root / "latents/v2/summary.json").read_text(encoding="utf-8"))
    assert latent_summary["complete"] and latent_summary["rows"] == len(clean)

    by_slot = defaultdict(Counter)
    flags = Counter()
    cells = Counter((r["slot_name"], r["character"]) for r in master)
    clean_cells = Counter((r["slot_name"], r["character"]) for r in clean)
    for row in master:
        by_slot[row["slot_name"]][row["v2_quality_tier"]] += 1
        for flag in row["v2_quality_flags"].split(";"):
            if flag:
                flags[flag] += 1
    summary = {
        **v2_summary,
        "characters": len({r["character"] for r in master}),
        "cells": len(cells), "singleton_cells": sum(v == 1 for v in cells.values()),
        "clean_cells": len(clean_cells), "clean_singleton_cells": sum(v == 1 for v in clean_cells.values()),
        "clean_selected_restoration_v2": sum(r["v2_selected_origin"] == "restoration_v2" for r in clean),
        "stroke_bank": stroke, "defect_bank": defect,
        "latents": latent_summary,
        "image_identity_checks": len(checked),
        "training_identity_fields": list(IDENTITY_FIELDS),
    }
    (root / "final_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(root / "FINAL_REPORT.md", summary, by_slot, flags.most_common(20))
    print(json.dumps({k: summary[k] for k in ("tier_counts", "clean_rows", "characters", "cells", "stroke_bank", "defect_bank", "latents")}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
