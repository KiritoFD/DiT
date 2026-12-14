"""Build publication-ready figures from committed pred_bias evidence."""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
CJK_FONT = font_manager.FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name()
plt.rcParams.update({"font.family": CJK_FONT, "font.sans-serif": [CJK_FONT, "Arial"], "font.size": 9,
                     "axes.unicode_minus": False, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.facecolor": "white"})
NAVY, BLUE, TEAL, AMBER, SLATE = "#18324B", "#3478A8", "#19877B", "#E0A545", "#536B7C"


def panel(ax, x, y, w, h, title, body, color=BLUE, fontsize=9):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                         linewidth=1.1, edgecolor=color, facecolor="white")
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * .70, title, color=color, weight="bold", ha="center", va="center", fontsize=fontsize)
    ax.text(x + w / 2, y + h * .35, body, color=NAVY, ha="center", va="center", fontsize=fontsize - 1.4,
            linespacing=1.3)


def arrow(ax, a, b, color=SLATE, style="-|>", lw=1.15, rad=0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=10, linewidth=lw,
                                 color=color, connectionstyle=f"arc3,rad={rad}"))


def architecture():
    fig, ax = plt.subplots(figsize=(11.4, 5.7))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    ax.text(.5, .955, "S4 原图生成器 | 潜空间 U-Net 与条件输入", ha="center", va="center",
            fontsize=18, weight="bold", color=NAVY)
    ax.text(.5, .895, "训练目标为 256×256 黑白原图，VAE 将其编码为 4×32×32 潜变量。字符标签只检索 STD，不作为网络输入。",
            ha="center", fontsize=9, color=SLATE)
    panel(ax, .035, .62, .135, .16, "原图 x", "256×256\n黑墨白底", TEAL)
    panel(ax, .035, .37, .135, .16, "VAE 潜变量 z", "4×32×32\n冻结编码器", TEAL)
    arrow(ax, (.102, .62), (.102, .54), TEAL)
    panel(ax, .24, .62, .15, .16, "标准字形 G", "软 STD · 1×64×64\n由字面与书体索引", AMBER)
    panel(ax, .24, .37, .15, .16, "书体 s", "楷 / 行 / 草\n条件嵌入", AMBER)
    panel(ax, .24, .12, .15, .16, "书家 w", "八位书家 ID\n含空条件行", AMBER)
    panel(ax, .48, .59, .19, .22, "编码器与中间层", "32² · 192 通道\n16² · 384 通道\n8² · 576 通道\n每尺度 4 个残差块", BLUE, 10)
    panel(ax, .48, .24, .19, .22, "STD 多尺度支路", "64 → 128 → 192 通道\n下采样为 32² / 16² / 8²\n投影后加到编码器", AMBER, 9)
    panel(ax, .735, .59, .15, .22, "中间注意力", "8² 特征\nSDPA · 64 维头", BLUE, 9)
    panel(ax, .735, .24, .15, .22, "R2 / I1 书家支路", "STD 与书家向量\n产生局部特征图\n注入 8² / 16² / 32²", TEAL, 9)
    panel(ax, .92, .44, .07, .20, "输出 v", "4 通道\n流匹配", NAVY, 8)
    arrow(ax, (.17, .45), (.48, .68)); arrow(ax, (.17, .45), (.48, .64), rad=-.07)
    arrow(ax, (.39, .70), (.48, .70), AMBER); arrow(ax, (.39, .45), (.48, .62), AMBER, rad=-.08)
    arrow(ax, (.39, .20), (.735, .32), TEAL, rad=-.12)
    arrow(ax, (.39, .20), (.48, .46), AMBER, rad=-.18)
    arrow(ax, (.67, .70), (.735, .70)); arrow(ax, (.81, .59), (.81, .46), TEAL)
    arrow(ax, (.885, .70), (.92, .56)); arrow(ax, (.885, .34), (.92, .51), TEAL)
    arrow(ax, (.67, .64), (.92, .50), rad=-.20)
    ax.text(.5, .045, "主干书家输入固定为空条件行 · 时间步与书体经 AdaGN 条件调制 · 训练时书家/书体条件随机丢弃",
            ha="center", fontsize=9, color=SLATE)
    fig.tight_layout(); fig.savefig(OUT / "architecture.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def priors():
    fig, ax = plt.subplots(figsize=(11.4, 5.7))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    ax.text(.5, .955, "先验进入模型的三种位置", ha="center", fontsize=18, weight="bold", color=NAVY)
    ax.text(.5, .895, "条件输入提供字形与书体，R2/I1 在局部特征上表达书家差异。几何监督属于独立消融支路。",
            ha="center", fontsize=9, color=SLATE)
    panel(ax, .04, .66, .20, .15, "字形布局", "STD 编码到 32² / 16² / 8²\n加到 U-Net 编码特征", AMBER, 9)
    panel(ax, .04, .40, .20, .15, "书体身份", "三类书体嵌入\n参与时间条件调制", AMBER, 9)
    panel(ax, .04, .14, .20, .15, "书家风格", "32 维书家向量\n学习局部风格图", TEAL, 9)
    panel(ax, .40, .55, .22, .20, "R2 表示", "STD 多尺度卷积\n× 书家向量投影\n生成局部特征场", TEAL, 10)
    panel(ax, .75, .55, .21, .20, "I1 注入", "当前隐藏特征 + STD + 风格场\n预测空间缩放 / 平移\n残差注入末个残差块", BLUE, 9)
    arrow(ax, (.24, .72), (.40, .69), AMBER); arrow(ax, (.24, .47), (.40, .61), AMBER)
    arrow(ax, (.24, .21), (.40, .57), TEAL, rad=-.10); arrow(ax, (.62, .65), (.75, .65), TEAL)
    panel(ax, .04, .02, .92, .075, "保持不变的训练目标", "单通道流匹配 · 本轮未加骨架、属性、STD 包络或跨书家速度差损失", SLATE, 9)
    ax.text(.5, .40, "另一路线的几何实验", ha="center", fontsize=11, weight="bold", color=NAVY)
    panel(ax, .39, .20, .25, .13, "图像几何表征", "I 墨迹 · S 骨架\nU/V 方向 · D 距离", SLATE, 9)
    panel(ax, .72, .20, .25, .13, "判别 / 蒸馏评估", "分类与属性原型\nFsoft 预测和生成域检查", SLATE, 9)
    arrow(ax, (.64, .265), (.72, .265), SLATE)
    fig.tight_layout(); fig.savefig(OUT / "priors.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def dataflow():
    fig, ax = plt.subplots(figsize=(11.4, 4.4))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    ax.text(.5, .94, "训练数据：扫描像素、标签与字形条件", ha="center", fontsize=18, weight="bold", color=NAVY)
    boxes = [(.035, "原扫描", "124,486 张\n113,272 JPG\n11,214 PNG", TEAL),
             (.275, "定制二值化", "逐图判极性\n局部红印判断\nOtsu + 连通域去噪", BLUE),
             (.515, "人工复核改标", "250 行 / 107 标签\n只改字面和字符 ID\n图库 STD 路径核验", AMBER),
             (.755, "VAE 与 U-Net", "8 个 latent 分片\n124,486 覆盖率 100%\nCSV 等概率采样", NAVY)]
    for x, title, body, color in boxes:
        panel(ax, x, .50, .205, .27, title, body, color, 9.5)
    for x1, x2 in ((.24, .275), (.48, .515), (.72, .755)):
        arrow(ax, (x1, .635), (x2, .635))
    ax.text(.16, .37, "原作 / 作者 / 书体 / 字面", ha="center", color=SLATE, fontsize=9)
    ax.text(.40, .37, "0 / 255 · 256×256\n长边 216 · 居中", ha="center", color=SLATE, fontsize=9)
    ax.text(.64, .37, "Std 映射表 · 13,302 条\n新字与书体均覆盖", ha="center", color=SLATE, fontsize=9)
    ax.text(.86, .37, "seed 90 · 50K 计划\n当前训练进行中", ha="center", color=SLATE, fontsize=9)
    ax.text(.5, .12, "CSV 中的 dataset_group 仍记录历史来源比例（new / flux），图像路径全部指向本轮原扫描二值图。",
            ha="center", color=NAVY, fontsize=9, weight="bold")
    fig.tight_layout(); fig.savefig(OUT / "dataflow.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def results():
    fig, axs = plt.subplots(1, 3, figsize=(11.4, 4.2), gridspec_kw={"width_ratios": [1.12, 1, 1]})
    fig.suptitle("3090 研究结果与当前训练进度", fontsize=16, weight="bold", color=NAVY, y=1.02)
    names = ["I", "IA", "F", "FA"]
    vals = [75.72, 76.70, 76.81, 76.56]
    bars = axs[0].bar(names, vals, color=[SLATE, BLUE, TEAL, AMBER], width=.68)
    axs[0].set_ylim(70, 78); axs[0].set_ylabel("同字跨书家判决准确率 (%)")
    axs[0].set_title("行书三帖留出")
    for rect, v in zip(bars, vals): axs[0].text(rect.get_x()+rect.get_width()/2, v+.12, f"{v:.2f}", ha="center", fontsize=8)
    axs[0].text(.5, .03, "FA − IA = −0.14 个百分点\n未证明加几何输入有稳定收益", transform=axs[0].transAxes,
                ha="center", color=SLATE, fontsize=8)
    balanced = [1.0, .8566, .95, .9911, .5236]
    labels = ["楷一/壹", "行一/壹", "楷万/萬", "行万/萬", "楷己/已"]
    bars = axs[1].barh(labels, np.array(balanced)*100, color=[TEAL, BLUE, TEAL, TEAL, AMBER])
    axs[1].set_xlim(0, 110); axs[1].set_xlabel("平衡准确率 (%)"); axs[1].set_title("不看字面进行二分")
    for rect, v in zip(bars, balanced): axs[1].text(v*100+1, rect.get_y()+rect.get_height()/2, f"{v*100:.1f}", va="center", fontsize=8)
    labels2 = ["原图 + IA → 原图", "原图 + IA → Flux", "Flux + IA → 原图", "Flux + IA → Flux", "混合 + IA → 原图"]
    vals2 = [73.37, 73.01, 71.18, 75.72, 74.77]
    axs[2].barh(labels2[::-1], vals2[::-1], color=[SLATE, SLATE, SLATE, SLATE, BLUE])
    axs[2].set_xlim(68, 78); axs[2].set_xlabel("准确率 (%)"); axs[2].set_title("训练来源与测试域")
    for y, v in enumerate(vals2[::-1]): axs[2].text(v+.12, y, f"{v:.2f}", va="center", fontsize=8)
    fig.text(.5, -.005, "判别器训练均为单种子、512 步。来源比较不等同于生成质量评测。", ha="center", color=SLATE, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "results.png", dpi=210, bbox_inches="tight"); plt.close(fig)


def label_gallery():
    rows = list(csv.DictReader((ROOT / "docs/pred_bias/binary/corrections.csv").open(encoding="utf-8-sig")))
    source = Image.open(ROOT / "docs/pred_bias/binary/corrections.png").convert("RGB")
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    selected = np.linspace(0, len(rows)-1, 30, dtype=int)
    tile_w, image_h, label_h, cols = 192, 66, 28, 5
    tile_h = image_h + label_h
    out = Image.new("RGB", (cols*tile_w, ((len(selected)+cols-1)//cols)*tile_h), "#edf2f4")
    draw = ImageDraw.Draw(out)
    for k, idx in enumerate(selected):
        row = rows[idx]
        x, y = (k%cols)*tile_w, (k//cols)*tile_h
        patch = source.crop((0, idx*53, source.width, idx*53+53))
        patch = patch.resize((tile_w, image_h), Image.Resampling.LANCZOS)
        out.paste(patch, (x, y))
        draw.text((x+3, y+image_h+2), f"行{row['row']}  {row['before']} → {row['after']}", font=font, fill="#18324b")
    out.save(OUT / "label_corrections.jpg", quality=90)


def binary_gallery():
    source = Image.open(ROOT / "docs/pred_bias/binary/compare.png").convert("RGB")
    out = Image.new("RGB", (source.width+22, source.height+50), "white")
    out.paste(source, (0, 28))
    draw = ImageDraw.Draw(out)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    labels = ["行号 / 原扫描", "原阈值基线", "局部校正", "原图二值化 v2"]
    x_positions = [95, 215, 345, 470]
    for x, label in zip(x_positions, labels): draw.text((x, 4), label, font=font, fill="#18324b")
    out.save(OUT / "binarization.jpg", quality=91)


def training_curve():
    steps, losses = [], []
    with (ROOT / "tmp/pdfs/live_training.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            steps.append(row["step"]); losses.append(row["fm"])
    fig, ax = plt.subplots(figsize=(9.7, 3.4))
    if len(steps) > 10:
        smooth = np.convolve(losses, np.ones(10)/10, mode="valid")
        ax.plot(steps, losses, color="#bbccd5", lw=.6, label="10 步日志均值")
        ax.plot(steps[9:], smooth, color=BLUE, lw=1.7, label="100 步滑动平滑")
    else:
        ax.plot(steps, losses, color=BLUE, marker="o", ms=3)
    ax.set(xlabel="训练步数", ylabel="流匹配损失", title=f"原图 S4 训练进程（最新 {steps[-1]} 步）")
    ax.grid(axis="y", color="#e5eaee", linewidth=.6); ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "training_curve.png", dpi=210, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    architecture(); priors(); dataflow(); results(); label_gallery(); binary_gallery(); training_curve()
