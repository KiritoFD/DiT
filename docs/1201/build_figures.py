"""Render the compact, evidence-backed figures used by README.md."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
EVIDENCE = json.loads((ROOT / "evidence.json").read_text(encoding="utf-8"))


def render() -> None:
    plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 10})
    fig = plt.figure(figsize=(14.0, 7.0), constrained_layout=False)
    grid = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.0, 1.0])
    coverage_ax = fig.add_subplot(grid[:, 0])

    support = EVIDENCE["top8_data_support"]["support_by_exact_writer_script_character_cell"]
    labels = ["0 张", "1–4 张", "≥5 张"]
    keys = ["zero", "one_to_four", "five_or_more"]
    x = np.arange(len(labels))
    width = 0.34
    for i, (name, color) in enumerate((("68k pure-clean", "#4c78a8"), ("124k flux-full", "#f58518"))):
        key = "pure_clean_68384" if i == 0 else "flux_full_124486"
        vals = [support[key][k] for k in keys]
        bars = coverage_ax.bar(x + (i - 0.5) * width, vals, width, label=name, color=color)
        coverage_ax.bar_label(bars, padding=2)
    coverage_ax.set_xticks(x, labels)
    coverage_ax.set_ylabel("测试图数（共 200 张）")
    coverage_ax.set_title("训练集扩大后，目标覆盖仍不完整")
    coverage_ax.legend(frameon=False)
    coverage_ax.set_ylim(0, 125)
    coverage_ax.grid(axis="y", alpha=0.2)

    names = ["V5\n60.7k", "pure\n50k", "full\n50k", "full\n80k"]
    arms = EVIDENCE["top8_eval200fix_n200"]["arms"]
    arm_keys = ["V5_resume_60672", "pure_clean_scratch_50000", "flux_full_scratch_50000_gpu", "flux_full_continue_80000_cpu"]
    cols = ["ssim", "lpips", "ink_iou", "fragment_ratio"]
    titles = ["SSIM ↑", "LPIPS ↓", "Ink-IoU ↑", "碎片比 ↓"]
    colors = ["#4c78a8", "#72b7b2", "#f58518", "#e45756"]
    for j, (metric, title) in enumerate(zip(cols, titles)):
        ax = fig.add_subplot(grid[j // 2, 1 + (j % 2)])
        values = [arms[k][metric] for k in arm_keys]
        bars = ax.bar(range(4), values, color=colors[j], alpha=0.88)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
        ax.set_xticks(range(4), names)
        ax.tick_params(axis="x", labelsize=9, pad=4)
        ax.set_title(title, weight="bold")
        ax.grid(axis="y", alpha=0.2)
        ax.set_ylim(min(values) - (max(values) - min(values)) * 0.7, max(values) + (max(values) - min(values)) * 0.55)

    fig.suptitle("S4 数据覆盖与指标权衡（eval200fix，n=200）", fontsize=14, weight="bold", y=0.98)
    fig.text(0.41, 0.925, "50k full-clean 在 GPU 评估；其余为 CPU。该面板曾参与配比选择。", fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.12, wspace=0.30, hspace=0.48)
    fig.savefig(ROOT / "coverage_and_tradeoffs.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    render()
