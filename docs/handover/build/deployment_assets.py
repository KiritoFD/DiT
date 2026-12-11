"""Lay out existing model outputs; no inference, image correction or GPU work."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "docs/handover/assets/final_ckpt_eval"
OUT = ROOT / "docs/handover/assets/deployment"
SLOTS = ["宋徽宗/楷", "王羲之/行", "王羲之/楷", "欧阳询/楷", "苏轼/行", "黄庭坚/行", "颜真卿/楷", "米芾/行", "怀素/草"]
UPDATED = ROOT / "docs/handover/assets/legacy96_same_grade"
EVAL_BASE = UPDATED if (UPDATED / "metrics_summary.json").is_file() else BASE
MANIFEST = json.loads((EVAL_BASE / "checkpoints_manifest.json").read_text(encoding="utf-8"))
PANELS = json.loads((BASE / "panels_manifest.json").read_text(encoding="utf-8"))
SUMMARY = json.loads((EVAL_BASE / "metrics_summary.json").read_text(encoding="utf-8"))
BY = {(r["candidate"], r["panel"]): r for r in SUMMARY["records"]}
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def short(name):
    if name.startswith(("binary96", "flux96")):
        return {"binary96_30k": "96 binary30k", "flux96_huaisu_20750": "96 怀素+750", "flux96_huaisu_21000": "96 怀素+1000"}[name]
    return name.replace("qwen_area_matched", "Qwen-area").replace("qwen_topology", "Qwen-topo").replace("pixel_partial", "pixel").replace("flux_full", "full").replace("std_envelope", "env").replace("_vae9k", "+9k").replace("_1125k", "112.5").replace("_115k", "115").replace("_110k", "110").replace("_103k", "103").replace("_100k", "100").replace("_50k", "50")


def font(size):
    return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)


def panel_rows(panel):
    info = PANELS["panels"][panel]
    path = BASE / Path(info["path"]).name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"], path
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == info["rows"]
    result = []
    for row in rows:
        index = int(row["draw_index"]) * 2 + int(row["noise_replicate"])
        assert int(row["img_id"]) % 1_000_000_000 == index
        if (BASE / "visuals" / panel / f"gt_{index}.png").is_file():
            result.append({**row, "index": index, "slot": f"{row['calligrapher']}/{row['script']}"})
    return result


ROWS = {panel: panel_rows(panel) for panel in ("train_sampler", "heldout_supported")}
SELECTED = {panel: [next(r for r in ROWS[panel] if r["slot"] == slot) for slot in SLOTS if slot in {r["slot"] for r in ROWS[panel]}] for panel in ROWS}


def image(canvas, path, x, y, size):
    with Image.open(path) as source:
        assert source.size == (256, 256), path
        canvas.paste(source.convert("RGB").resize((size, size), Image.Resampling.LANCZOS), (x, y))
    ImageDraw.Draw(canvas).rectangle((x, y, x + size, y + size), outline="#ccd4dc", width=1)


def candidate_sheet(name, panel):
    rows = SELECTED[panel]
    canvas = Image.new("RGB", (1800, 918), "white")
    draw = ImageDraw.Draw(canvas)
    for i, row in enumerate(rows):
        x, y = (i % 3) * 600 + 12, (i // 3) * 306 + 2
        label = f"{row['slot']} · {row['character']} · {row['source_img_id']}"
        draw.text((x, y), label, font=font(26), fill="#20364a")
        for j, prefix in enumerate(("gt", name)):
            path = BASE / "visuals" / panel / f"{prefix}_{row['index']}.png"
            image(canvas, path, x + j * 276, y + 34, 268)
    if len(rows) == 8:
        draw.multiline_text((1212, 674), "王羲之 / 行\n本 heldout 面板无样本\n不可据 seen 推断泛化", font=font(27), fill="#687989", spacing=12)
    directory = OUT / "sheets" / name
    directory.mkdir(parents=True, exist_ok=True)
    canvas.save(directory / f"{panel}.png")


def candidate_sheet_2up(name):
    """Compact 6-seen + 6-heldout GT/model grid for dense 2-up appendix cards."""
    seen_picks = [
        next(r for r in ROWS["train_sampler"] if r["index"] == idx)
        for idx in (0, 4, 8, 16, 18, 50)
    ]
    held_picks = [
        next(r for r in ROWS["heldout_supported"] if r["index"] == idx)
        for idx in (0, 4, 100, 188, 284, 18)
    ]
    cell_w, pair_sz, top_h = 330, 146, 36
    row_h = top_h + pair_sz + 14
    canvas = Image.new("RGB", (6 * cell_w + 16, 2 * row_h + 10), "white")
    draw = ImageDraw.Draw(canvas)
    for r_idx, (panel, band_label, band_color, rows) in enumerate([
        ("train_sampler", "SEEN", "#1D5B79", seen_picks),
        ("heldout_supported", "HELD", "#1B6B4A", held_picks),
    ]):
        y0 = 6 + r_idx * row_h
        for c_idx, row in enumerate(rows):
            x0 = 8 + c_idx * cell_w
            draw.rectangle((x0, y0, x0 + 50, y0 + 26), fill=band_color)
            draw.text((x0 + 6, y0 + 2), band_label, font=font(17), fill="white")
            draw.text((x0 + 56, y0 + 1), f"{row['slot']}·{row['character']}", font=font(21), fill="#12263A")
            image(canvas, BASE / "visuals" / panel / f"gt_{row['index']}.png", x0, y0 + top_h, pair_sz)
            image(canvas, BASE / "visuals" / panel / f"{name}_{row['index']}.png", x0 + pair_sz + 8, y0 + top_h, pair_sz)
    directory = OUT / "sheets_2up"
    directory.mkdir(parents=True, exist_ok=True)
    canvas.save(directory / f"{name}.png")


def comparison(rows, panel, names, filename, title):
    size, row_height, left, top = 220, 268, 238, 88
    canvas = Image.new("RGB", (left + (len(names) + 1) * 234, top + len(rows) * row_height + 12), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), title, font=font(27), fill="#12263A")
    for j, name in enumerate(["gt"] + names):
        draw.text((left + j * 234 + 8, 50), "GT" if name == "gt" else short(name), font=font(21), fill="#12263A")
    for i, row in enumerate(rows):
        y = top + i * row_height
        draw.multiline_text((12, y + 66), f"{row['slot']} · {row['character']}\nID {row['source_img_id']}", font=font(22), fill="#12263A", spacing=9)
        for j, name in enumerate(["gt"] + names):
            image(canvas, BASE / "visuals" / panel / f"{name}_{row['index']}.png", left + j * 234, y, size)
    directory = OUT / "comparisons"
    directory.mkdir(parents=True, exist_ok=True)
    canvas.save(directory / filename)


def mixed_atlas(items, names, filename, title, size=184):
    """Multi-panel comparison grid mixing seen and/or heldout rows."""
    col_step = size + 12
    left, top, row_h = 230, 76, size + 20
    width = left + (len(names) + 1) * col_step + 8
    height = top + len(items) * row_h + 10
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, width, 38), fill="#12263A")
    draw.text((14, 6), title, font=font(22), fill="white")
    for j, name in enumerate(["gt"] + names):
        lbl = "GT 真迹" if name == "gt" else short(name)
        draw.text((left + j * col_step + 4, 44), lbl, font=font(20), fill="#12263A")
    for i, (panel, row) in enumerate(items):
        y = top + i * row_h
        if i % 2 == 1:
            draw.rectangle((4, y - 4, width - 4, y + size + 10), fill="#F8FAFC")
        tag = "SEEN" if panel == "train_sampler" else "HELD"
        tag_col = "#1D5B79" if panel == "train_sampler" else "#1B6B4A"
        draw.rectangle((10, y + 36, 74, y + 64), fill=tag_col)
        draw.text((16, y + 38), tag, font=font(18), fill="white")
        draw.multiline_text((10, y + 72), f"{row['slot']} · {row['character']}\nID {row['source_img_id']}", font=font(20), fill="#12263A", spacing=6)
        for j, name in enumerate(["gt"] + names):
            image(canvas, BASE / "visuals" / panel / f"{name}_{row['index']}.png", left + j * col_step, y + 2, size)
    directory = OUT / "comparisons"
    directory.mkdir(parents=True, exist_ok=True)
    canvas.save(directory / filename)


def charts():
    from matplotlib.ticker import MaxNLocator
    directory = OUT / "charts"
    directory.mkdir(parents=True, exist_ok=True)
    names = [c["name"] for c in MANIFEST["candidates"]]
    metrics = ["ssim", "lpips", "ink_iou", "skel_iou", "frag_ratio", "soft_ink_ratio"]
    labels = ["SSIM ↑", "LPIPS ↓", "Ink-IoU ↑", "Skel-IoU ↑", "|Frag-1| ↓", "|Ink-1| ↓"]
    values = np.array([[BY[n, "heldout_supported"]["metrics"][m] for m in metrics] for n in names])
    costs = values.copy()
    costs[:, [0, 2, 3]] *= -1
    costs[:, 4:] = np.abs(values[:, 4:] - 1)
    ranks = np.empty_like(costs)
    for j in range(len(metrics)):
        for i in range(len(names)):
            ranks[i, j] = 1 + (costs[:, j] < costs[i, j]).sum()
    fig, ax = plt.subplots(figsize=(9.2, 8.8))
    im = ax.imshow(ranks, cmap="RdYlGn_r", vmin=1, vmax=len(names), aspect="auto")
    ax.set_xticks(range(len(metrics)), labels, fontsize=10)
    ax.set_yticks(range(len(names)), [short(n) for n in names], fontsize=9)
    for i in range(len(names)):
        for j in range(len(metrics)):
            col = "white" if ranks[i, j] <= 4 or ranks[i, j] >= 22 else "#111827"
            ax.text(j, i, str(int(ranks[i, j])), ha="center", va="center", fontsize=8.5, fontweight="bold", color=col)
    fig.colorbar(im, ax=ax, shrink=0.85, label="名次：1 最好；绿优、红差")
    fig.tight_layout()
    fig.savefig(directory / "metric_ranks.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    chosen = ["pair_110k_vae9k", "pixel_partial_1125k", "qwen_area_matched_115k_vae9k", "clean57_115k", "patchgan_115k"]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.2))
    for ax, m in zip(axes.flat, metrics):
        deltas = [next(d for d in SUMMARY["paired_deltas_vs_pair110"] if d["candidate"] == n and d["panel"] == "heldout_supported") for n in chosen]
        means = np.array([d["metrics"][m] for d in deltas])
        low = np.array([d["bootstrap95"][m]["low"] for d in deltas])
        high = np.array([d["bootstrap95"][m]["high"] for d in deltas])
        ax.errorbar(means, range(len(chosen)), xerr=[means - low, high - means], fmt="o", capsize=3.5, color="#1D5B79", lw=1.6, ms=5)
        ax.axvline(0, color="#9E2A2B", lw=0.9, ls="--", alpha=0.75)
        ax.set_yticks(range(len(chosen)), [short(n) for n in chosen], fontsize=8.5)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", linestyle=":", alpha=0.45)
        ax.set_title(f"{m} Δ vs pair110", fontsize=10.5, fontweight="bold", color="#12263A")
    fig.tight_layout()
    fig.savefig(directory / "paired_intervals.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Front-candidate 9-slot (8 heldout + Global) Ink-IoU and Frag Ratio comparison
    front_m = ["pair_110k_vae9k", "pair_110k", "flux_full_100k", "pixel_partial_1125k", "qwen_area_matched_115k_vae9k", "freq_115k_vae9k", "binary96_30k"]
    h_slots = [s for s in SLOTS if s != "王羲之/行"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.2), sharey=True)
    ink_mat = np.array([[BY[c, "heldout_supported"]["slot_metrics"][s]["ink_iou"] for s in h_slots] for c in front_m])
    frag_mat = np.array([[BY[c, "heldout_supported"]["slot_metrics"][s]["frag_ratio"] for s in h_slots] for c in front_m])
    im1 = ax1.imshow(ink_mat, cmap="YlGnBu", vmin=0.14, vmax=0.43, aspect="auto")
    ax1.set_xticks(range(len(h_slots)), h_slots, rotation=25, ha="right", fontsize=8.5)
    ax1.set_yticks(range(len(front_m)), [short(c) for c in front_m], fontsize=9)
    ax1.set_title("Heldout Ink-IoU ↑（按书家槽）", fontsize=10.5, fontweight="bold", color="#12263A")
    for i in range(len(front_m)):
        for j in range(len(h_slots)):
            v = ink_mat[i, j]
            ax1.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8, color="white" if v > 0.31 else "#111827")
    frag_err = np.abs(frag_mat - 1.0)
    im2 = ax2.imshow(np.clip(frag_err, 0, 3.0), cmap="RdYlGn_r", vmin=0.0, vmax=2.5, aspect="auto")
    ax2.set_xticks(range(len(h_slots)), h_slots, rotation=25, ha="right", fontsize=8.5)
    ax2.set_title("Heldout Frag（越近 1.0 越好；>2 偏碎，<0.6 偏粘连）", fontsize=10.5, fontweight="bold", color="#12263A")
    for i in range(len(front_m)):
        for j in range(len(h_slots)):
            v = frag_mat[i, j]
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if frag_err[i, j] > 1.7 else "#111827")
    fig.tight_layout()
    fig.savefig(directory / "slot_matrix_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for candidate in MANIFEST["candidates"]:
        for panel in SELECTED:
            candidate_sheet(candidate["name"], panel)
        candidate_sheet_2up(candidate["name"])
    defaults = ["flux_full_50k", "flux_full_100k", "pair_110k", "pair_110k_vae9k"]
    comparison([SELECTED["train_sampler"][0], SELECTED["train_sampler"][-1]], "train_sampler", defaults, "front_seen.png", "Seen：早期主线 → 100k → pair110 → VAE9k")
    mixed_atlas(
        [("train_sampler", SELECTED["train_sampler"][0]),
         ("train_sampler", SELECTED["train_sampler"][-1]),
         ("heldout_supported", SELECTED["heldout_supported"][0]),
         ("heldout_supported", SELECTED["heldout_supported"][-1])],
        ["flux_full_50k", "flux_full_100k", "pair_110k", "pair_110k_vae9k", "binary96_30k"],
        "front_seen_heldout.png",
        "核心主线与 96 审美备选 · 训练集(Seen)与测试集(Heldout)同源对照",
        size=192,
    )
    atlas_cols = ["flux_full_100k", "pair_110k", "pair_110k_vae9k", "pixel_partial_1125k", "qwen_area_matched_115k_vae9k", "freq_115k_vae9k", "binary96_30k"]
    seen_order = [next(r for r in ROWS["train_sampler"] if r["index"] == idx) for idx in (0, 2, 6, 4, 8, 10, 12, 16, 18, 24, 50)]
    mixed_atlas([("train_sampler", r) for r in seen_order], atlas_cols, "atlas_seen_11.png", "训练集 Seen 全 11 源图 · 七大核心模型逐字横评（左 GT，同固定噪声）", size=176)
    held_order = [next(r for r in ROWS["heldout_supported"] if r["index"] == idx) for idx in (0, 2, 4, 100, 68, 188, 284, 238, 118, 18)]
    mixed_atlas([("heldout_supported", r) for r in held_order], atlas_cols, "atlas_heldout_10.png", "测试集 Heldout 全 10 源图 · 七大核心模型逐字横评（左 GT，同固定噪声）", size=184)
    rows = [r for r in ROWS["heldout_supported"] if r["slot"] == "宋徽宗/楷"]
    comparison(rows, "heldout_supported", ["flux_full_50k", "flux_full_100k", "pair_110k", "pair_110k_vae9k", "qwen_area_matched_115k_vae9k"], "huizong_heldout.png", "宋徽宗楷书 · 固定三例 · 相同噪声")
    rows = [next(r for r in ROWS["train_sampler"] if r["slot"] == "宋徽宗/楷" and r["source_img_id"] == iid) for iid in ("1078195", "313814", "1087870")]
    comparison(rows, "train_sampler", ["flux_full_50k", "pair_110k_vae9k", "clean57_115k", "patchgan_115k"], "huizong_seen.png", "宋徽宗楷书 · 三个 seen · 清洗/对抗臂退化对照")
    rows = [SELECTED["heldout_supported"][-1], SELECTED["heldout_supported"][4], SELECTED["heldout_supported"][6]]
    comparison(rows, "heldout_supported", ["pair_110k", "pair_110k_vae9k", "clean57_115k", "patchgan_115k"], "cursive_running.png", "草书/行书 · 固定样例 · 墨量与结构共同复核")
    rows = [SELECTED["train_sampler"][-1], SELECTED["train_sampler"][5], SELECTED["train_sampler"][7]]
    comparison(rows, "train_sampler", ["pair_110k", "pair_110k_vae9k", "clean57_115k", "patchgan_115k"], "cursive_running_seen.png", "草书/行书 · Seen 训练样例 · 同 GT/噪声对照")
    aesthetic_models = ["binary96_30k", "flux96_huaisu_20750", "flux96_huaisu_21000", "flux_full_100k"]
    aesthetic_samples = {"train_sampler": [50, 18], "heldout_supported": [18, 118]}
    for panel, indices in aesthetic_samples.items():
        rows = [next(r for r in ROWS[panel] if r["index"] == index) for index in indices]
        comparison(rows, panel, aesthetic_models, f"aesthetic_{panel}.png", "美学对照 · 同请求/噪声 · " + ("共同 train" if panel == "train_sampler" else "heldout"))
    charts()
    provenance = {
        "source": "docs/handover/assets/final_ckpt_eval/visuals",
        "panel_identity": "three small CSV SHA256 match panels_manifest; idx=2*draw_index+noise_replicate",
        "display": "RGB conversion and Lanczos display scaling only; no crop, alignment, threshold, repair or inference; no image/latent hash",
        "selection": "first locally archived noise_replicate=0 per writer/script; fixed identically for all candidates, not quality ranked",
        "samples": {p: [{k:r[k] for k in ("index", "source_img_id", "slot", "character", "eval_noise_seed")} for r in rows] for p,rows in ROWS.items()},
        "candidate_sheet_pairs": len(MANIFEST["candidates"]) * sum(len(rows) for rows in SELECTED.values()),
        "unique_source_images_in_package": sum(len(rows) for rows in ROWS.values()),
        "aesthetic_comparisons": {"candidates": aesthetic_models, "indices": aesthetic_samples,
                                  "selection": "four of the already fixed 21 source images, selected after viewing to explain aesthetic preferences and defects; not a blind preference test or new inference"},
        "rank_direction": "cost=-SSIM,-InkIoU,-SkelIoU,+LPIPS,abs(Frag-1),abs(SoftInk-1); rank1 best",
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Built {provenance['candidate_sheet_pairs']} GT/model pairs across {len(MANIFEST['candidates'])} candidates; 21 distinct source images + seen/heldout atlases + 2-up sheets.")


if __name__ == "__main__":
    main()
