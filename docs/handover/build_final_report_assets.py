"""Build charts and visual sheets for the final checkpoint evaluation report."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "docs/handover/assets/final_ckpt_eval"
VIS = ASSET / "visuals"
OUT = ASSET / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FONT = "C:/Windows/Fonts/msyh.ttc"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

summary = json.loads((ASSET / "metrics_summary.json").read_text(encoding="utf-8"))
manifest = json.loads((ASSET / "checkpoints_manifest.json").read_text(encoding="utf-8"))
records = summary["records"]
df = pd.DataFrame([{**{k: r[k] for k in ("candidate", "group", "step", "panel", "vae", "near_blank_rate")}, **r["metrics"]} for r in records])
candidates = manifest["candidates"]
names = [c["name"] for c in candidates]

METHODS = {
    "flux_full_50k": "full-clean 124,486 行从头训练；S4 配方，50k step 的早期主线快照。",
    "flux_full_100k": "同一 full-clean 从头训练主线继续到 100k，是所有后训练分支的共同父点。",
    "std_envelope_103k": "100k 续训 3k；以 STD 字心包络 W(G) 做空间加权 FM。",
    "std_envelope_110k": "100k 续训 10k；同一 STD 包络加权 FM 的完整终点。",
    "pair_103k": "std-envelope 路线增加 25% 同字跨书家 velocity-pair 监督，续训 3k。",
    "pair_110k": "pair 路线完整终点；W(G) + 25% Δv，是后续多数后训练臂的起点。",
    "freq_1125k": "pair110 全模型续训 2.5k；潜空间 2D FFT 高频加权 FM。",
    "freq_115k": "pair110 全模型续训 5k；同一高频 FM 终点。",
    "clean57_1125k": "pair110 在 57k clean 子集续训 2.5k；宋徽宗/怀素各 12.5%，W(G)+25%Δv+低中噪像素监督。",
    "clean57_115k": "clean57k 臂完整终点；分布更换、全模型更新与专项配比共同作用。",
    "patchgan_1125k": "pair110 在 clean57k 上续训 2.5k；LPIPS + PatchGAN + 低噪像素/过墨保护。",
    "patchgan_115k": "PatchGAN 臂完整终点；目标含 restoration_v2 的抽细/孔洞纹理。",
    "pixel_partial_1125k": "pair110 在原 124k 上局部解冻，低噪 sharp/complete；训练中断但 112.5k 原子权重有效。",
    "qwen_topology_1125k": "pair110 专用 mix50 续训 2.5k；25% 原 GT + 25% Qwen 拓扑闭合目标 + 50% 其他槽回放。",
    "qwen_topology_115k": "Qwen 拓扑闭合 mix50 完整终点；local pixel/complete，无 pair loss。",
    "qwen_area_matched_1125k": "同上，但 Qwen 目标先按原 GT 二值墨面积做 0–12px 自适应膨胀，续训 2.5k。",
    "qwen_area_matched_115k": "面积匹配 Qwen mix50 完整终点；只校准总墨量，不修正字形拓扑。",
}
for c in candidates:
    if c["name"] not in METHODS:
        METHODS[c["name"]] = f"{c['name'].replace('_vae9k','')} 权重不变，推理时换用已发布的 decoder-polish VAE9k；不是新训练臂。"

EFFECTS = {
    "flux_full_50k": "整体最弱；结构、墨量和感知指标均明显落后，只作训练早期参照。",
    "flux_full_100k": "比 50k 全面改善，但 Frag 仍偏高；是后训练收益的可靠父点。",
    "std_envelope_103k": "相对 100k 有改善但未超过 pair 路线；Frag 偏高。",
    "std_envelope_110k": "SSIM/LPIPS/Ink-IoU 均优于 100k，但 Frag 仍差于 pair110。",
    "pair_103k": "较 std-envelope 同 step 更好，但尚未达到 pair110 的综合水平。",
    "pair_110k": "当前最均衡的完整训练终点；SSIM、LPIPS、Ink-IoU、骨架均处于第一梯队。",
    "freq_1125k": "墨量略高，但 SSIM/LPIPS 没有稳定收益，Frag 反而略升。",
    "freq_115k": "与 pair110 总体接近；高频锐化没有转化为稳定的部署收益。",
    "clean57_1125k": "已出现明显欠墨和碎裂，Ink-IoU/Frag/soft ink 均退化。",
    "clean57_115k": "退化加重；训练 loss 下降但输出变淡、变碎，不能部署。",
    "patchgan_1125k": "感知/对抗监督带来更严重的欠墨与组件碎裂，SSIM 也下降。",
    "patchgan_115k": "本组最差之一；Frag 约 2.23，soft ink 约 0.77，视觉枯碎。",
    "pixel_partial_1125k": "heldout SSIM/LPIPS 点估计略好，Frag 下降；但训练未完整跑完，只作候选不作最终默认。",
    "qwen_topology_1125k": "SSIM 接近 pair110，但 Ink-IoU 和墨量下降；Qwen 整字重绘风险仍在。",
    "qwen_topology_115k": "继续训练未带来收益；输出偏淡，结构保持变差。",
    "qwen_area_matched_1125k": "Frag 明显下降、墨量略恢复，但 SSIM/LPIPS/Ink-IoU 仍不及 pair110。",
    "qwen_area_matched_115k": "Frag 接近 1，适合作为“完整度优先”候选；但相似度和感知质量仍偏弱。",
    "pair_110k_vae9k": "train SSIM 第一，heldout SSIM 第二且 Ink-IoU 第一；Frag 明显下降，LPIPS 略升。综合部署首选。",
    "flux_full_100k_vae9k": "相对 100k 改善 Frag 和 SSIM，但仍不如 pair110+VAE9k。",
    "freq_115k_vae9k": "Frag/墨量较好，但 SSIM/LPIPS 不如 pair110+VAE9k。",
    "patchgan_115k_vae9k": "VAE9k 无法挽救 PatchGAN 的欠墨/碎裂，仍显著退化。",
    "qwen_topology_115k_vae9k": "Frag 降低但墨量仍不足，LPIPS 明显变差。",
    "qwen_area_matched_115k_vae9k": "Frag 最接近 1、墨量较高；但 SSIM/LPIPS/Ink-IoU 仍低于 pair110+VAE9k，是完整度优先备选。",
}


def font(size):
    return ImageFont.truetype(FONT, size)


def short(name):
    return name.replace("qwen_area_matched", "Qwen-area").replace("qwen_topology", "Qwen-topo").replace("_vae9k", "+9k").replace("_1125k", " 112.5k").replace("_115k", " 115k").replace("_110k", " 110k").replace("_103k", " 103k").replace("_100k", " 100k").replace("_50k", " 50k")


def savefig(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def make_charts():
    train = df[df.panel == "train_sampler"].set_index("candidate")
    held = df[df.panel == "heldout_supported"].set_index("candidate")
    common = [n for n in names if n in train.index and n in held.index]
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    ax.scatter(train.loc[common, "ssim"], held.loc[common, "ssim"], c=np.arange(len(common)), cmap="tab20", s=42)
    lo = min(train.loc[common, "ssim"].min(), held.loc[common, "ssim"].min()) - .005
    hi = max(train.loc[common, "ssim"].max(), held.loc[common, "ssim"].max()) + .005
    ax.plot([lo, hi], [lo, hi], "--", color="#888", lw=1)
    for n in ["pair_110k", "pair_110k_vae9k", "pixel_partial_1125k", "qwen_area_matched_115k_vae9k", "clean57_115k", "patchgan_115k"]:
        ax.annotate(short(n), (train.loc[n, "ssim"], held.loc[n, "ssim"]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Train sampler SSIM")
    ax.set_ylabel("Heldout supported SSIM")
    ax.set_title("训练采样与 heldout 的泛化差距")
    ax.grid(alpha=.2)
    savefig(fig, "train_heldout_gap.png")

    metrics = ["ssim", "lpips", "ink_iou", "frag_ratio", "soft_ink_ratio", "skel_iou"]
    directions = {"ssim": 1, "lpips": -1, "ink_iou": 1, "frag_ratio": -1, "soft_ink_ratio": -1, "skel_iou": 1}
    labels = {"ssim": "SSIM↑", "lpips": "LPIPS↓", "ink_iou": "Ink-IoU↑", "frag_ratio": "|Frag−1|↓", "soft_ink_ratio": "|SoftInk−1|↓", "skel_iou": "Skel-IoU↑"}
    rank = pd.DataFrame(index=common)
    for m in metrics:
        if m == "frag_ratio":
            v = (held.loc[common, m] - 1).abs()
        elif m == "soft_ink_ratio":
            v = (held.loc[common, m] - 1).abs()
        else:
            v = held.loc[common, m] * directions[m]
        rank[m] = v.rank(ascending=True, method="average")
    rank = rank.loc[rank.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    im = ax.imshow(rank.values, cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(len(metrics)), [labels[m] for m in metrics], rotation=25, ha="right")
    ax.set_yticks(range(len(rank)), [short(n) for n in rank.index], fontsize=8)
    ax.set_title("Heldout supported 相对排名（仅用于定位权衡，不是单一总榜）")
    fig.colorbar(im, ax=ax, label="rank (1 = best)")
    savefig(fig, "heldout_metric_rank_heatmap.png")

    top = ["pair_110k", "pair_110k_vae9k", "pixel_partial_1125k", "freq_115k_vae9k", "qwen_area_matched_115k_vae9k", "qwen_topology_1125k"]
    slots = sorted({slot for rec in records if rec["panel"] == "heldout_supported" for slot in rec["slot_metrics"]})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for ax, metric in zip(axes.flat, ["ssim", "lpips", "ink_iou", "frag_ratio"]):
        mat = np.array([[next(r for r in records if r["candidate"] == n and r["panel"] == "heldout_supported")["slot_metrics"][s][metric] for s in slots] for n in top])
        im = ax.imshow(mat, cmap="RdYlGn_r" if metric in ("lpips", "frag_ratio") else "RdYlGn", aspect="auto")
        ax.set_xticks(range(len(slots)), slots, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(top)), [short(n) for n in top], fontsize=8)
        ax.set_title(metric)
    fig.suptitle("重点候选的 heldout 分槽表现")
    fig.tight_layout()
    savefig(fig, "top_candidates_slot_heatmap.png")

    deltas = [r for r in summary["paired_deltas_vs_pair110"] if r["panel"] == "heldout_supported"]
    chosen = ["clean57_115k", "patchgan_115k", "qwen_topology_115k", "qwen_area_matched_115k", "pair_110k_vae9k", "pixel_partial_1125k"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, metric in zip(axes.flat, ["ssim", "lpips", "ink_iou", "frag_ratio", "soft_ink_ratio", "skel_iou"]):
        vals, lows, highs = [], [], []
        for n in chosen:
            r = next(x for x in deltas if x["candidate"] == n)
            vals.append(r["metrics"][metric]); lows.append(r["bootstrap95"][metric]["low"]); highs.append(r["bootstrap95"][metric]["high"])
        y = np.arange(len(chosen))
        ax.barh(y, vals, color=["#4c78a8" if n == "pair_110k_vae9k" else "#e45756" if n in ("clean57_115k", "patchgan_115k") else "#72b7b2" for n in chosen])
        ax.errorbar(vals, y, xerr=[np.array(vals)-np.array(lows), np.array(highs)-np.array(vals)], fmt="none", ecolor="#333", capsize=3, lw=1)
        ax.axvline(0, color="#555", lw=.8)
        ax.set_yticks(y, [short(n) for n in chosen], fontsize=8)
        ax.set_title(metric + " Δ vs pair110")
    fig.suptitle("失败臂与重点候选的 heldout 配对差值（95% 字符簇 bootstrap）")
    fig.tight_layout()
    savefig(fig, "paired_deltas_vs_pair110.png")


def sample_meta(panel):
    rows = []
    for line in (ASSET / "evaluation_plan.tsv").read_text(encoding="utf-8").splitlines():
        name, ckpt, p, csv_path, vae = line.split("\t")
        if p == panel:
            import csv as _csv
            with open(ASSET / Path(csv_path).name, encoding="utf-8-sig", newline="") as stream:
                rows = list(_csv.DictReader(stream))
            break
    rows = [r for r in rows if r["noise_replicate"] == "0"]
    by = {}
    for r in rows:
        r["idx"] = str(int(r["draw_index"]) * 2 + int(r["noise_replicate"]))
        slot = (r["calligrapher"], r["script"])
        if slot not in by:
            by[slot] = r
    hz = [r for r in rows if r["calligrapher"] == "宋徽宗" and r["script"] == "楷"]
    for r in hz[1:3]:
        if r["img_id"] not in {x["img_id"] for x in by.values()}:
            by[("宋徽宗", "楷", r["img_id"])] = r
    return list(by.values())


def paste_cell(canvas, draw, path, x, y, size, label=None, caption=None):
    image = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    canvas.paste(image, (x, y))
    draw.rectangle((x, y, x + size, y + size), outline="#d0d0d0", width=1)
    if label:
        draw.text((x + 3, y + size + 3), label, font=font(12), fill="#222")
    if caption:
        draw.text((x + 3, y + size + 20), caption, font=font(11), fill="#555")


def make_top_poster(panel, top_names, filename):
    meta = sample_meta(panel)
    size, gap, margin, label_w = 150, 7, 16, 150
    header, row_h, footer = 92, 188, 34
    width = margin * 2 + label_w + (len(top_names) + 1) * (size + gap) - gap
    height = header + len(meta) * row_h + footer
    canvas = Image.new("RGB", (width, height), "white"); draw = ImageDraw.Draw(canvas)
    draw.text((margin, 10), ("Heldout supported" if panel == "heldout_supported" else "Train sampler") + " · 重点 checkpoint 视觉对照", font=font(22), fill="#172033")
    draw.text((margin, 42), "固定样本、固定噪声；只做显示缩放。图像用于定性复核，数值见排行榜与分槽表。", font=font(13), fill="#536175")
    x = margin + label_w
    for name in ["GT"] + top_names:
        draw.text((x + 4, 70), "GT" if name == "GT" else short(name), font=font(13), fill="#172033")
        x += size + gap
    for i, r in enumerate(meta):
        y = header + i * row_h; idx = r["idx"]
        draw.multiline_text((margin, y + 45), f"{r['calligrapher']}·{r['script']}·{r['character']}\nsource={r['source_img_id']}", font=font(13), fill="#172033", spacing=5)
        x = margin + label_w
        paste_cell(canvas, draw, VIS / panel / f"gt_{idx}.png", x, y, size)
        x += size + gap
        for name in top_names:
            paste_cell(canvas, draw, VIS / panel / f"{name}_{idx}.png", x, y, size)
            rec = next(r0 for r0 in records if r0["candidate"] == name and r0["panel"] == panel)
            # per-sample metric from CSV is not copied; show aggregate in header only
            x += size + gap
    draw.text((margin, height - 24), "图像用于定性复核；最终选择同时依据 train/heldout 指标、分槽表现与运行完整性。", font=font(12), fill="#65748b")
    canvas.save(OUT / filename)


def make_candidate_sheet(candidate):
    name = candidate["name"]
    panels = [("train_sampler", sample_meta("train_sampler")[:3]), ("heldout_supported", sample_meta("heldout_supported")[:3])]
    size, gap, margin, label_w = 145, 6, 14, 135
    rows = panels[0][1] + panels[1][1]
    header, row_h, footer = 118, 178, 30
    width = margin * 2 + label_w + 2 * (size + gap) - gap
    height = header + len(rows) * row_h + footer
    canvas = Image.new("RGB", (width, height), "white"); draw = ImageDraw.Draw(canvas)
    draw.text((margin, 8), f"{short(name)} · step {candidate['step']}" + (" · VAE9k" if candidate["vae"] else ""), font=font(20), fill="#172033")
    method = METHODS[name]
    # simple wrap
    line = ""
    for j, ch in enumerate(method):
        line += ch
        if len(line) >= 48:
            draw.text((margin, 38 + (j // 48) * 18), line, font=font(12), fill="#536175"); line = ""
    if line:
        draw.text((margin, 38 + (len(method) // 48) * 18), line, font=font(12), fill="#536175")
    x = margin + label_w
    draw.text((x + 35, 92), "GT", font=font(13), fill="#172033")
    draw.text((x + size + gap + 35, 92), "Model output", font=font(13), fill="#172033")
    for i, (panel, r) in enumerate([(p, r) for p, rs in panels for r in rs]):
        y = header + i * row_h; idx = r["idx"]
        draw.multiline_text((margin, y + 35), f"{'TRAIN' if panel=='train_sampler' else 'HELDOUT'}\n{r['calligrapher']}·{r['script']}·{r['character']}\n{r['source_img_id']}", font=font(12), fill="#172033", spacing=4)
        paste_cell(canvas, draw, VIS / panel / f"gt_{idx}.png", x, y, size)
        paste_cell(canvas, draw, VIS / panel / f"{name}_{idx}.png", x + size + gap, y, size)
    draw.text((margin, height - 22), EFFECTS[name], font=font(11), fill="#444")
    canvas.save(OUT / f"ckpt_{name}.png")


def make_candidate_compact_sheet(candidate):
    name = candidate["name"]
    train_meta = sample_meta("train_sampler")
    held_meta = sample_meta("heldout_supported")
    train_by_slot = {(r["calligrapher"], r["script"]): r for r in train_meta}
    held_by_slot = {(r["calligrapher"], r["script"]): r for r in held_meta}
    train_slots = [("宋徽宗", "楷"), ("王羲之", "行"), ("颜真卿", "楷"), ("怀素", "草")]
    held_slots = [("宋徽宗", "楷"), ("怀素", "草"), ("欧阳询", "楷"), ("黄庭坚", "行")]
    chosen = [("train_sampler", train_by_slot[s]) for s in train_slots] + [("heldout_supported", held_by_slot[s]) for s in held_slots]
    width, height = 1600, 650
    canvas = Image.new("RGB", (width, height), "white"); draw = ImageDraw.Draw(canvas)
    draw.text((16, 10), f"{short(name)} · step {candidate['step']}" + (" · VAE9k" if candidate["vae"] else ""), font=font(24), fill="#172033")
    draw.text((16, 42), "上行：训练集 seen 样本；下行：heldout supported。每格左 GT、右模型输出。", font=font(14), fill="#536175")
    cell_w, cell_h, gap, margin = 386, 270, 12, 16
    image_size = 176
    for i, (panel, r) in enumerate(chosen):
        col, row = i % 4, i // 4
        x = margin + col * (cell_w + gap); y = 76 + row * (cell_h + 10)
        kind = "TRAIN SEEN" if panel == "train_sampler" else "HELDOUT"
        draw.text((x, y), f"{kind} · {r['calligrapher']}·{r['script']}·{r['character']} · {r['source_img_id']}", font=font(14), fill="#172033")
        paste_cell(canvas, draw, VIS / panel / f"gt_{r['idx']}.png", x, y + 24, image_size)
        paste_cell(canvas, draw, VIS / panel / f"{name}_{r['idx']}.png", x + image_size + 8, y + 24, image_size)
    canvas.save(OUT / f"compact_{name}.png")


def main():
    make_charts()
    top = ["pair_110k", "pair_110k_vae9k", "pixel_partial_1125k", "freq_115k_vae9k", "qwen_area_matched_115k_vae9k", "qwen_topology_1125k"]
    make_top_poster("heldout_supported", top, "poster_heldout_top.png")
    make_top_poster("train_sampler", top, "poster_train_top.png")
    for c in candidates:
        make_candidate_sheet(c)
        make_candidate_compact_sheet(c)
    (OUT / "candidate_notes.json").write_text(json.dumps({"methods": METHODS, "effects": EFFECTS}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("figures", len(list(OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
