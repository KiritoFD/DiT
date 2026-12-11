"""Build the compact LaTeX deployment report and compile it with XeLaTeX."""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "docs/handover/assets/final_ckpt_eval"
FIG = ASSET / "figures"
TEX = ROOT / "docs/handover/FINAL_CHECKPOINT_EVALUATION_20261207.tex"
PDF = ROOT / "docs/handover/FINAL_CHECKPOINT_EVALUATION_20261207.pdf"

summary = json.loads((ASSET / "metrics_summary.json").read_text(encoding="utf-8"))
manifest = json.loads((ASSET / "checkpoints_manifest.json").read_text(encoding="utf-8"))
panels = json.loads((ASSET / "panels_manifest.json").read_text(encoding="utf-8"))
notes = json.loads((FIG / "candidate_notes.json").read_text(encoding="utf-8"))
methods, effects = notes["methods"], notes["effects"]
records = summary["records"]
by = {(r["candidate"], r["panel"]): r for r in records}
candidates = manifest["candidates"]

SLOTS = ["宋徽宗/楷", "王羲之/行", "王羲之/楷", "欧阳询/楷", "苏轼/行", "黄庭坚/行", "颜真卿/楷", "米芾/行", "怀素/草"]
SLOT_LABELS = ["宋楷", "王行", "王楷", "欧楷", "苏行", "黄行", "颜楷", "米行", "怀草"]


def esc(value):
    return str(value).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def short(name):
    return name.replace("qwen_area_matched", "Qwen-area").replace("qwen_topology", "Qwen-topo").replace("_vae9k", "+VAE9k").replace("_1125k", " 112.5k").replace("_115k", " 115k").replace("_110k", " 110k").replace("_103k", " 103k").replace("_100k", " 100k").replace("_50k", " 50k")


def method_text(c):
    name = c["name"]
    if name.endswith("_vae9k"):
        return methods[name.removesuffix("_vae9k")] + " 推理换用 VAE9k，不是新训练臂。"
    return methods[name]


def fmt(value, digits=3):
    return f"{value:.{digits}f}"


def candidate_catalog():
    rows = []
    for c in candidates:
        name = c["name"]
        train = by[(name, "train_sampler")]
        held = by[(name, "heldout_supported")]
        slot_values = held["slot_metrics"]
        best = max(slot_values, key=lambda s: slot_values[s]["ssim"])
        worst = min(slot_values, key=lambda s: slot_values[s]["ssim"])
        strong_weak = f"强 {best} {slot_values[best]['ssim']:.3f}; 弱 {worst} {slot_values[worst]['ssim']:.3f}"
        rows.append(
            f"{esc(short(name))} & {c['step']} & {esc(method_text(c))} & {esc(effects[name])} & "
            f"{train['metrics']['ssim']:.3f} & {held['metrics']['ssim']:.3f} & {held['metrics']['lpips']:.3f} & "
            f"{held['metrics']['ink_iou']:.3f} & {held['metrics']['frag_ratio']:.2f} & {held['metrics']['soft_ink_ratio']:.2f} & {esc(strong_weak)} \\\\"
        )
    return "\n".join(rows)


def metric_matrix(panel, mode):
    rows = []
    for c in candidates:
        name = c["name"]
        rec = by[(name, panel)]
        cells = []
        for slot in SLOTS:
            if slot not in rec["slot_metrics"]:
                cells.append("--")
                continue
            m = rec["slot_metrics"][slot]
            if mode == "train_ssim":
                cells.append(f"{m['ssim']:.3f}")
            elif mode == "held_s_i":
                cells.append(f"{m['ssim']:.3f}/{m['ink_iou']:.3f}")
            elif mode == "held_f_ink":
                cells.append(f"{m['frag_ratio']:.2f}/{m['soft_ink_ratio']:.2f}")
            else:
                raise ValueError(mode)
        rows.append(f"{esc(short(name))} & " + " & ".join(cells) + r" \\")
    return "\n".join(rows)


def visual_pages():
    chunks = [candidates[i:i + 3] for i in range(0, len(candidates), 3)]
    pages = []
    for index, chunk in enumerate(chunks):
        body = []
        for c in chunk:
            path = (FIG / f"compact_{c['name']}.png").relative_to(TEX.parent).as_posix()
            body.append(r"\includegraphics[width=\linewidth]{" + path + "}")
        if len(chunk) < 3:
            body.append(r"\par\small\textbf{视觉复核要点：}同时看笔画粗细、缺口连接、是否改字、是否错误粘连；Frag 下降不等于修复成功。")
        pages.append("\n".join(body))
    return pages


def build_tex():
    train_count = panels["panels"]["train_sampler"]["rows"]
    held_count = panels["panels"]["heldout_supported"]["rows"]
    ood_count = panels["panels"]["heldout_unsupported"]["rows"]
    total_generated = train_count * len(candidates) + held_count * len(candidates) + ood_count * 5
    pair9 = by[("pair_110k_vae9k", "heldout_supported")]
    pixel = by[("pixel_partial_1125k", "heldout_supported")]
    qarea9 = by[("qwen_area_matched_115k_vae9k", "heldout_supported")]
    d9 = next(r for r in summary["paired_deltas_vs_pair110"] if r["candidate"] == "pair_110k_vae9k" and r["panel"] == "heldout_supported")
    dp = next(r for r in summary["paired_deltas_vs_pair110"] if r["candidate"] == "pixel_partial_1125k" and r["panel"] == "heldout_supported")
    dq = next(r for r in summary["paired_deltas_vs_pair110"] if r["candidate"] == "qwen_area_matched_115k_vae9k" and r["panel"] == "heldout_supported")

    def delta(d, key):
        return f"{d['metrics'][key]:+.4f} [{d['bootstrap95'][key]['low']:+.4f},{d['bootstrap95'][key]['high']:+.4f}]"

    visuals = visual_pages()
    visual_tex = "\n".join(r"\clearpage" + "\n" + page for page in visuals)
    return r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=12mm,top=13mm,bottom=14mm]{geometry}
\usepackage{ctex}
\usepackage{fontspec}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{tabularx}
\usepackage{array}
\usepackage{multirow}
\usepackage{pdflscape}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage{enumitem}
\usepackage{hyperref}
\usepackage{float}
\usepackage{placeins}
\usepackage{needspace}
\setCJKmainfont{Microsoft YaHei}
\setCJKsansfont{Microsoft YaHei}
\definecolor{ink}{HTML}{102A43}
\definecolor{muted}{HTML}{526777}
\definecolor{good}{HTML}{2F855A}
\definecolor{bad}{HTML}{C53030}
\definecolor{warn}{HTML}{DD6B20}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small Checkpoint 部署评估}
\fancyhead[R]{\small 2026-12-07}
\fancyfoot[C]{\thepage}
\renewcommand{\headrulewidth}{0.3pt}
\setlength{\parindent}{0pt}
\setlength{\parskip}{3pt}
\setlength{\tabcolsep}{2.5pt}
\setlist[itemize]{leftmargin=14pt,itemsep=1pt,topsep=2pt}
\setlist[enumerate]{leftmargin=16pt,itemsep=1pt,topsep=2pt}
\titleformat{\section}{\Large\bfseries\color{ink}}{\thesection}{0.5em}{}
\titleformat{\subsection}{\large\bfseries\color{ink}}{\thesubsection}{0.5em}{}
\newcommand{\metric}[1]{\textcolor{ink}{\textbf{#1}}}
\begin{document}

\begin{titlepage}
\vspace*{8mm}
{\Huge\bfseries\color{ink} Checkpoint 最终部署评估\par}
\vspace{4mm}
{\Large 训练集 seen 采样 + Heldout 双面板\par}
\vspace{2mm}
{\large 23 个模型/VAE 候选 · 17 个唯一权重 · 51 组评测 · """ + f"{total_generated:,}" + r""" 张生成图\par}
\vspace{10mm}
\begin{center}
\begin{tabularx}{\linewidth}{@{}p{38mm}X@{}}
\toprule
\textbf{默认部署} & \textbf{pair110 + VAE9k}。完整训练终点中综合最均衡：Train SSIM 第一，heldout SSIM 第二且 Ink-IoU 第一，Frag 明显下降；LPIPS 比原 VAE pair110 略升。\\
\textbf{实验候选} & pixel partial 112.5k：heldout SSIM/LPIPS 点估计略好，但训练未完整跑完，不能作为最终默认。\\
\textbf{场景备选} & Qwen-area 115k + VAE9k：Frag 最接近 1、墨量较高，但 SSIM/LPIPS/Ink-IoU 仍低于默认，仅适合“完整度优先”场景。\\
\textbf{不再部署} & clean57k、PatchGAN、Qwen-topology；FFT 无稳定收益。\\
\bottomrule
\end{tabularx}
\end{center}
\vfill
{\small 评估完成：2026-12-07 02:39 +0800。GPU 已空闲。本报告先给每个 checkpoint 的方法、效果与分书家表现，再给训练集 seen 与 heldout 样例，最后写归因与复现资产。}
\end{titlepage}

\section{最终判断}
\begin{center}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llrrrrrr@{}}
\toprule
候选 & Train SSIM & Held SSIM & Held LPIPS & Held Ink-IoU & Held Frag & Held SoftInk & 定位\\
\midrule
pair110+VAE9k & """ + f"{by[('pair_110k_vae9k','train_sampler')]['metrics']['ssim']:.4f} & {pair9['metrics']['ssim']:.4f} & {pair9['metrics']['lpips']:.4f} & {pair9['metrics']['ink_iou']:.4f} & {pair9['metrics']['frag_ratio']:.3f} & {pair9['metrics']['soft_ink_ratio']:.3f}" + r""" & 综合首选\\
pixel partial 112.5k & """ + f"{by[('pixel_partial_1125k','train_sampler')]['metrics']['ssim']:.4f} & {pixel['metrics']['ssim']:.4f} & {pixel['metrics']['lpips']:.4f} & {pixel['metrics']['ink_iou']:.4f} & {pixel['metrics']['frag_ratio']:.3f} & {pixel['metrics']['soft_ink_ratio']:.3f}" + r""" & 未完成候选\\
Qwen-area 115k+VAE9k & """ + f"{by[('qwen_area_matched_115k_vae9k','train_sampler')]['metrics']['ssim']:.4f} & {qarea9['metrics']['ssim']:.4f} & {qarea9['metrics']['lpips']:.4f} & {qarea9['metrics']['ink_iou']:.4f} & {qarea9['metrics']['frag_ratio']:.3f} & {qarea9['metrics']['soft_ink_ratio']:.3f}" + r""" & 完整度优先\\
pair110 原 VAE & """ + f"{by[('pair_110k','train_sampler')]['metrics']['ssim']:.4f} & {by[('pair_110k','heldout_supported')]['metrics']['ssim']:.4f} & {by[('pair_110k','heldout_supported')]['metrics']['lpips']:.4f} & {by[('pair_110k','heldout_supported')]['metrics']['ink_iou']:.4f} & {by[('pair_110k','heldout_supported')]['metrics']['frag_ratio']:.3f} & {by[('pair_110k','heldout_supported')]['metrics']['soft_ink_ratio']:.3f}" + r""" & 稳定 baseline\\
\bottomrule
\end{tabular}}
\end{center}

\textbf{相对 pair110 的 heldout 配对差值（95\% 字符簇 bootstrap）：}
\begin{center}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}p{42mm}rrrrr@{}}
\toprule
候选 & $\Delta$SSIM & $\Delta$LPIPS & $\Delta$Ink-IoU & $\Delta$Frag & $\Delta$SoftInk\\
\midrule
pair110+VAE9k & """ + f"{delta(d9,'ssim')} & {delta(d9,'lpips')} & {delta(d9,'ink_iou')} & {delta(d9,'frag_ratio')} & {delta(d9,'soft_ink_ratio')}" + r""" \\
pixel partial & """ + f"{delta(dp,'ssim')} & {delta(dp,'lpips')} & {delta(dp,'ink_iou')} & {delta(dp,'frag_ratio')} & {delta(dp,'soft_ink_ratio')}" + r""" \\
Qwen-area+VAE9k & """ + f"{delta(dq,'ssim')} & {delta(dq,'lpips')} & {delta(dq,'ink_iou')} & {delta(dq,'frag_ratio')} & {delta(dq,'soft_ink_ratio')}" + r""" \\
\bottomrule
\end{tabular}}
\end{center}

\begin{center}
\colorbox{warn!12}{\parbox{0.96\linewidth}{\small\textbf{边界：}pixel partial 训练在 113,890 中断，只有 112.5k 原子权重；Qwen-area 只校准总墨量，不修正错字/断笔。两者都不能替代 pair110+VAE9k 成为通用默认。}}
\end{center}

\clearpage
\begin{landscape}
\section{Checkpoint 部署档案}
{\small 每个候选给方法、效果、训练/heldout 总指标与 heldout 最强/最弱书家槽。分书家数值矩阵见下一节。}
\begin{longtable}{@{}p{25mm}p{12mm}p{58mm}p{55mm}rrrrrrp{31mm}@{}}
\toprule
Checkpoint & Step & 训练/推理方法 & 效果特点 & Train S & Held S & Held L & Held I & Held F & Held Ink & Held 强/弱槽\\
\midrule
\endhead
""" + candidate_catalog() + r"""
\bottomrule
\end{longtable}
\end{landscape}

\clearpage
\begin{landscape}
\section{分书家表现矩阵}
\subsection{Train sampler SSIM（训练集 seen 采样）}
{\small 数值为 SSIM；训练采样面板是 in-sample 拟合诊断，不用于泛化排名。}
\begin{center}
\scriptsize
\begin{tabular}{@{}l""" + "r" * len(SLOTS) + r"""@{}}
\toprule
Checkpoint & """ + " & ".join(SLOT_LABELS) + r"""\\
\midrule
""" + metric_matrix("train_sampler", "train_ssim") + r"""
\bottomrule
\end{tabular}
\end{center}

\clearpage
\subsection{Heldout SSIM / Ink-IoU}
{\small 每格为 SSIM/Ink-IoU；王羲之行在 heldout 中无样本，以 -- 表示。}
\begin{center}
\scriptsize
\begin{tabular}{@{}l""" + "r" * len(SLOTS) + r"""@{}}
\toprule
Checkpoint & """ + " & ".join(SLOT_LABELS) + r"""\\
\midrule
""" + metric_matrix("heldout_supported", "held_s_i") + r"""
\bottomrule
\end{tabular}
\end{center}

\clearpage
\subsection{Heldout Frag / SoftInk}
{\small 每格为 Frag/SoftInk；Frag 目标约为 1，SoftInk 目标约为 1。}
\begin{center}
\scriptsize
\begin{tabular}{@{}l""" + "r" * len(SLOTS) + r"""@{}}
\toprule
Checkpoint & """ + " & ".join(SLOT_LABELS) + r"""\\
\midrule
""" + metric_matrix("heldout_supported", "held_f_ink") + r"""
\bottomrule
\end{tabular}
\end{center}
\end{landscape}

\clearpage
\section{视觉样例：训练集 seen + Heldout}
{\small 每个 checkpoint 8 组样例：上行 4 个训练集 seen 样本，下行 4 个 heldout supported 样本；每格左 GT、右模型输出。只做显示缩放，不裁切、不配准、不修笔画。}
""" + visual_tex + r"""

\clearpage
\section{全量指标与泛化}
\subsection{Train sampler 排行榜}
{\small 200 次生产分布采样 $\times$ 2 噪声 = 400 张/候选。}
\begin{center}
\scriptsize
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
Checkpoint & SSIM$\uparrow$ & LPIPS$\downarrow$ & Ink-IoU$\uparrow$ & Skel$\uparrow$ & Frag$\approx1$ & SoftInk$\approx1$ & Hole$\downarrow$ & Blank$\downarrow$\\
\midrule
""" + "\n".join(
    f"{esc(short(r['candidate']))} & {r['metrics']['ssim']:.4f} & {r['metrics']['lpips']:.4f} & {r['metrics']['ink_iou']:.4f} & {r['metrics']['skel_iou']:.4f} & {r['metrics']['frag_ratio']:.3f} & {r['metrics']['soft_ink_ratio']:.3f} & {r['metrics']['hole_pred']:.4f} & {r['near_blank_rate']:.3f} \\\\"
    for r in sorted([x for x in records if x["panel"] == "train_sampler"], key=lambda x: (-x["metrics"]["ssim"], x["metrics"]["lpips"]))
) + r"""
\bottomrule
\end{tabular}
\end{center}

\clearpage
\subsection{Heldout supported 排行榜}
{\small 154 个 heldout 图 $\times$ 2 噪声 = 308 张/候选；跨槽按生产概率加权。}
\begin{center}
\scriptsize
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
Checkpoint & SSIM$\uparrow$ & LPIPS$\downarrow$ & Ink-IoU$\uparrow$ & Skel$\uparrow$ & Frag$\approx1$ & SoftInk$\approx1$ & Hole$\downarrow$ & Blank$\downarrow$\\
\midrule
""" + "\n".join(
    f"{esc(short(r['candidate']))} & {r['metrics']['ssim']:.4f} & {r['metrics']['lpips']:.4f} & {r['metrics']['ink_iou']:.4f} & {r['metrics']['skel_iou']:.4f} & {r['metrics']['frag_ratio']:.3f} & {r['metrics']['soft_ink_ratio']:.3f} & {r['metrics']['hole_pred']:.4f} & {r['near_blank_rate']:.3f} \\\\"
    for r in sorted([x for x in records if x["panel"] == "heldout_supported"], key=lambda x: (-x["metrics"]["ssim"], x["metrics"]["lpips"]))
) + r"""
\bottomrule
\end{tabular}
\end{center}

\clearpage
\subsection{训练—heldout 差距与指标排名}
\begin{center}
\includegraphics[width=0.78\linewidth]{assets/final_ckpt_eval/figures/train_heldout_gap.png}
\end{center}
\begin{center}
\includegraphics[width=0.92\linewidth]{assets/final_ckpt_eval/figures/heldout_metric_rank_heatmap.png}
\end{center}

\clearpage
\subsection{重点候选分槽热图与配对差值}
\begin{center}
\includegraphics[width=0.95\linewidth]{assets/final_ckpt_eval/figures/top_candidates_slot_heatmap.png}
\end{center}
\begin{center}
\includegraphics[width=0.98\linewidth]{assets/final_ckpt_eval/figures/paired_deltas_vs_pair110.png}
\end{center}

\clearpage
\section{失败归因（简洁版）}
\begin{enumerate}
\item \textbf{clean57k：}数据分布与目标纹理同时改变。restoration\_v2 本身减墨 21--28\% 且带干枯孔洞；全模型续训学入欠墨/碎裂。Ink-IoU、Frag、SoftInk 同步恶化。
\item \textbf{PatchGAN：}在同样的 clean57k 目标上加入 LPIPS + PatchGAN，放大坏纹理；Frag 2.05--2.23、SoftInk 0.77--0.78，是本次最严重退化之一。
\item \textbf{FFT：}高频 FM 没有稳定提升 SSIM/LPIPS，Frag 也未改善；只改变边缘噪声，不改笔画拓扑。
\item \textbf{Qwen-topology：}全量目标平均只保留约 25\% 原 GT 墨迹，结构保持仅 4.4\%；训练学到了整字重绘、缺墨和细印刷体风格。
\item \textbf{Qwen-area：}面积匹配明显改善 Frag 与墨量，证明粗细/墨量确实是问题；但错字、断笔、重叠仍在，所以相似度与感知指标仍低于 pair110+VAE9k。
\item \textbf{VAE9k：}解码器级修正能降 Frag、改善部分墨量，但不能挽救坏权重；收益来自“好权重 + 更稳解码器”的组合。
\end{enumerate}

\section{部署建议}
\begin{itemize}
\item \textbf{通用默认：}pair110 + VAE9k。
\item \textbf{完整度优先：}Qwen-area 115k + VAE9k，需在真实业务集 A/B。
\item \textbf{实验候选：}pixel partial 112.5k，必须重新完整训练并复评。
\item \textbf{不再部署：}clean57k、PatchGAN、Qwen-topology；FFT 无稳定收益。
\end{itemize}

\textbf{验收边界：}当前 heldout 是历史复用面板，不是未触碰终测；缺王羲之行样本；没有线上请求日志，“生产分布”指训练采样器分布。Frag 不能单独作为越低越好的 gate。

\section{复现资产}
\begin{itemize}
\item \path{docs/handover/assets/final_ckpt_eval/checkpoints_manifest.json}：候选路径、step、SHA、VAE 身份。
\item \path{docs/handover/assets/final_ckpt_eval/panels_manifest.json}：train/heldout 面板合同与 SHA。
\item \path{docs/handover/assets/final_ckpt_eval/metrics_summary.csv/json}：全量指标、分槽指标、配对 bootstrap。
\item \path{docs/handover/assets/final_ckpt_eval/figures/}：矩阵图、Poster 与 23 个 checkpoint 的紧凑视觉页。
\item 远端逐样本 CSV/PNG/噪声 seed：\path{4090:/root/Workspace/DiT/assets/flux-full/final_random_eval_20261206/}。
\end{itemize}

\end{document}
"""


def main():
    TEX.write_text(build_tex(), encoding="utf-8")
    subprocess.run(["latexmk", "-xelatex", "-interaction=nonstopmode", "-halt-on-error", TEX.name], cwd=TEX.parent, check=True)
    print(PDF)
    print(PDF.stat().st_size)


if __name__ == "__main__":
    main()
