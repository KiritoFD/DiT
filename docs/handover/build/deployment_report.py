"""Generate the refactored deployment handover PDF from frozen metrics and visual sheets."""
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / "docs/handover"
BASE = DEST / "assets/final_ckpt_eval"
UPDATED = DEST / "assets/legacy96_same_grade"
TEX = DEST / "DEPLOYMENT_HANDOVER_20261207.tex"
PDF = DEST / "DEPLOYMENT_HANDOVER_20261207.pdf"
EVAL_BASE = UPDATED if (UPDATED / "metrics_summary.json").is_file() else BASE
SUMMARY = json.loads((EVAL_BASE / "metrics_summary.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((EVAL_BASE / "checkpoints_manifest.json").read_text(encoding="utf-8"))
BY = {(r["candidate"], r["panel"]): r for r in SUMMARY["records"]}
CANDIDATES = {c["name"]: c for c in MANIFEST["candidates"]}
SLOTS = ["宋徽宗/楷", "王羲之/行", "王羲之/楷", "欧阳询/楷", "苏轼/行", "黄庭坚/行", "颜真卿/楷", "米芾/行", "怀素/草"]
SLOT_SHORT = {
    "宋徽宗/楷": "宋楷", "王羲之/行": "王行", "王羲之/楷": "王楷",
    "欧阳询/楷": "欧楷", "苏轼/行": "苏行", "黄庭坚/行": "黄行",
    "颜真卿/楷": "颜楷", "米芾/行": "米行", "怀素/草": "怀草",
}
LEGACY = [n for n in CANDIDATES if n.startswith(("binary96", "flux96"))]
LEGACY_PICK = "binary96_30k"
FRONT = [
    "pair_110k_vae9k", "pair_110k", "flux_full_100k", "binary96_30k",
    "qwen_area_matched_115k_vae9k", "freq_115k_vae9k", "pixel_partial_1125k",
]
ORDER = FRONT + [n for n in CANDIDATES if n not in FRONT]

METHODS = {
    "flux_full_50k": "124,486 行 full-clean 从头训练的 50k 快照；用于展示主线早期拟合进度，不可与旧数据版本 S4 混同。",
    "flux_full_100k": "124,486 行 full-clean 九槽重配比续训至 100k 的共同完整父点；保留原生墨色与稳健结体，作为通用部署推荐与主基线父点。",
    "std_envelope_103k": "从 100k 续训 3k；引入推理可见 STD 字心包络空间加权 FM W(G)，未加入同字跨书家配对与速度差。",
    "std_envelope_110k": "STD 包络臂续训 10k 的完整生成器终点；Heldout 指标不及 100k 父点，证明单加空间包络无净收益。",
    "pair_103k": "100k 父点叠加 STD 包络 W(G)、25% 同字跨书家配对采样与纯噪声端点速度差 Δv 监督，续训 3k 中间点。",
    "pair_110k": "同一配对路线续训 10k 的完整生成器主基线；全槽 Ink-IoU 显著抬升（.290→.307），是后续 FFT/pixel/clean57k/Qwen 实验共同起点。",
    "freq_1125k": "pair110 在原 full-clean 上全模型续训 2.5k；潜空间 rFFT 高频加权 FM，宋徽宗楷与米芾行 Ink-IoU 局部走高。",
    "freq_115k": "pair110 的 FFT 高频 FM 臂完整 5k 终点；整体泛化未稳健胜过基线，且 Heldout 出现 1/308 near-blank。",
    "clean57_1125k": "pair110 在 57,074 行 clean 子集全模型续训 2.5k；专项配比、W(G)+Δv 与像素代理同变，已现明显减墨。",
    "clean57_115k": "clean57k 专项臂完整 5k 终点；restoration_v2 减墨/孔洞混杂与采样同步改变导致宋楷、怀草显著碎裂抽淡。",
    "patchgan_1125k": "pair110 在 clean57k 上续训 2.5k；引入 AlexNet LPIPS、Patch discriminator、低噪像素监督与过墨上限。",
    "patchgan_115k": "同一 PatchGAN 臂完整 5k 终点；判别器将训练目标白孔纹理学入输出，导致全槽组件碎裂恶化，明确淘汰。",
    "pixel_partial_1125k": "pair110 在原 full-clean 上局部解冻（R2/I1+decoder.2/output）；低噪图像梯度/core 像素监督 112.5k 原子快照（后续 113890 停止）。",
    "qwen_topology_1125k": "pair110 的宋徽宗 mix50 臂续训 2.5k（25% 原 GT 锚点、25% raw Qwen 拓扑目标、50% 其他槽回放）；无 pair loss。",
    "qwen_topology_115k": "raw Qwen 拓扑目标 mix50 臂完整 5k 终点；目标整字重绘与减墨严重拖累宋徽宗 Ink-IoU，拒绝替换。",
    "qwen_area_matched_1125k": "同一 mix50 配比，先将 Qwen 拓扑图按原 GT 二值墨面积做 0–12px 椭圆核自适应膨胀后续训 2.5k。",
    "qwen_area_matched_115k": "面积匹配 Qwen mix50 臂完整 5k 终点；虽恢复宋楷墨量，但粗化并伴随局部结构偏差。",
    "binary96_30k": "96 旧 Top8 binary 线 30k 原子权重（16,228 行、15 个实际观测槽，独立于 full-clean）；4090 按共同全灰 GT/STD/噪声同等级重评。",
    "flux96_huaisu_20750": "96 怀素 FLUX +750（由 binary20k EMA 初始化、新优化器，累计 20,750 步）；保持原生成器与默认 VAE。",
    "flux96_huaisu_21000": "96 怀素 FLUX +1000（同由 binary20k EMA 分叉，累计 21,000 步）；非 30k 续训，留档历史对比。",
}

EFFECTS = {
    "flux_full_50k": "早期主线参照：结构骨架与墨重合较弱（Held I .2672），Heldout 怀素“來”走形明显；用于观察主线演进起点。",
    "flux_full_100k": "通用部署推荐：原 VAE 下结体、留白与原生墨色最自然；Heldout 持/樂/健/且表现突出，虽 Seen 欧楷“大”有轻微飞白麻点且宋楷细笔偏碎，整体最稳妥。",
    "std_envelope_103k": "中间快照：单加可见包络 W(G) 未产生净收益。",
    "std_envelope_110k": "不推荐替换：Heldout SSIM/LPIPS/Ink-IoU 全部略逊 100k 父点，仅怀草 Frag 下降且黄行组件偏多。",
    "pair_103k": "配对续训中间点：王楷与黄行 Ink-IoU 已开始上扬。",
    "pair_110k": "开发主基线 & Track 1/3 对照组：Seen/Heldout 全面稳健，王楷/黄行长笔提升显著、修补了欧楷“大”麻点；宋楷细笔偶有断裂且怀草 Held I 仅 .168。",
    "freq_1125k": "局部高频中间点：宋楷/米行 IoU 升高，其余楷槽同步下滑。",
    "freq_115k": "不作通用升级：虽提高宋楷（.337）与米行（.371），但 Heldout 出现 1/308 near-blank 且对黄行长笔造成畸变。",
    "clean57_1125k": "拒绝：专项槽先出现显著减墨（宋楷 M .644）与碎裂。",
    "clean57_115k": "明确淘汰：宋楷 IoU 跌至 .167、墨量 .595，怀草 Frag 恶化至 4.43，Seen 源图同样抽淡。",
    "patchgan_1125k": "拒绝：GAN 局部纹理监督将目标白孔带入输出（宋楷 Frag 3.70 / 怀草 5.50）。",
    "patchgan_115k": "明确淘汰：全槽严重欠墨碎裂（宋楷/怀草/黄行 Frag 4.34/5.94/4.19），保留作负结果。",
    "pixel_partial_1125k": "未完成研究候选（113890 停止）：黄庭坚行书全榜最佳（S .610 / I .428）且 LPIPS 全线最低（.4348），但整体优势区间跨零、宋楷 Seen 微降。",
    "qwen_topology_1125k": "不推荐：宋楷 IoU 降至 .236、墨量 .675，其他槽无法掩盖专项损伤。",
    "qwen_topology_115k": "明确淘汰：宋楷 IoU 进一步跌至 .219、墨量 .630，学会了整字重绘倾向。",
    "qwen_area_matched_1125k": "面积膨胀中间参照：宋楷墨量 .972、Frag 2.00。",
    "qwen_area_matched_115k": "完整度权衡候选：Frag 显著压低但 Ink-IoU 不及 pair110，需查局部粗化与错连。",
    "pair_110k_vae9k": "首轮 Decoder A/B 实验组：完整继承 pair110 骨架优势并将全局 Frag 从 1.380 降至 1.161（宋楷 2.47→1.89），同时伴 LPIPS +.0029 与严格骨架 -.00085 代价。",
    "flux_full_100k_vae9k": "父点交叉解码参照：用于隔离 VAE9k 对 100k 的纯渲染效果（宋楷 Frag 2.91→2.23）。",
    "freq_115k_vae9k": "Track 5 专项对比项：宋楷 IoU .337 / 米行 .371 居前，但 Heldout“健”右部错笔与“二”闭环幻觉警示不可全槽替换。",
    "patchgan_115k_vae9k": "明确淘汰：换装 VAE9k 后宋楷/怀草 Frag 仍达 3.57/5.07，证明 Decoder 无法挽救退化生成器。",
    "qwen_topology_115k_vae9k": "明确淘汰：VAE9k 未恢复宋楷减墨与字形偏移（IoU .218 / M .630）。",
    "qwen_area_matched_115k_vae9k": "Track 4 完整度优先 A/B 候选：全局 Frag 1.008 最贴近 1（宋楷 1.41 / 颜楷 1.12），代价是宋楷偏粗（IoU .284）及王楷/欧楷组件偏粘连。",
}

for _n in LEGACY:
    _h = BY[_n, "heldout_supported"]["metrics"]
    EFFECTS[_n] = (
        f"96 旧线同等级重评：共同面板 SSIM {_h['ssim']:.4f}、LPIPS {_h['lpips']:.4f}、Ink-IoU {_h['ink_iou']:.4f}，"
        "四项主指标及 Frag 均劣于 pair110；作为历史参照留档，不替代主线。"
    )
EFFECTS[LEGACY_PICK] = (
    "Track 2 浓墨/简洁草势审美备选（96 三份视觉首选）：怀素“夕/來”下行干练、回环连贯，欧楷“乘”锐利；"
    "但在宋楷“持/穡”及黄行“健”存在严重结构失真，“且”内腔粘连，且王羲之行未训练，严禁全槽覆盖。"
)

ROLES = {n: "保留比较" for n in CANDIDATES}
ROLES.update({
    "pair_110k_vae9k": "首轮 A/B",
    "pair_110k": "A/B 主基线",
    "pixel_partial_1125k": "研究快照",
    "qwen_area_matched_115k_vae9k": "完整度 A/B",
    "freq_115k_vae9k": "专槽比较",
    "flux_full_100k": "部署推荐",
    "flux_full_50k": "早期参照",
})
ROLES.update({n: "96 附录比较" for n in LEGACY})
ROLES[LEGACY_PICK] = "审美备选"
for _n in CANDIDATES:
    if _n.startswith(("clean57", "patchgan", "qwen_topology")):
        ROLES[_n] = "拒绝替换"

AB_FIT = {
    "pair_110k_vae9k": "Track 1（vs 原 VAE pair110）与 Track 4（vs Qwen-area+9k）：重点检验低 Frag 是否转为人工盲评胜率，以及宋楷/怀草 LPIPS 副作用。",
    "pair_110k": "Track 1（Decoder 对照基线）与 Track 3（vs full 100k）：检验跨书家配对+Δv 在王楷、欧楷“大”和全槽 Ink-IoU 的实际净收益。",
    "flux_full_100k": "Track 2（vs 96 binary30k）与 Track 3 基线：作为原生墨色、清晰笔画层次与字内留白的通用推荐对照组。",
    "binary96_30k": "Track 2 审美实验组（偏浓墨与简洁草势）：限非宋楷/非王行请求，重点验证怀素/草及部分厚重楷书的用户偏好。",
    "qwen_area_matched_115k_vae9k": "Track 4 完整度实验组（vs pair110+9k）：限“断笔零容忍/完整度优先”场景，验收断笔下降与粗化/粘连的平衡点。",
    "freq_115k_vae9k": "Track 5 Shadow/离线盲评（vs pair110+9k）：仅对比宋徽宗/楷与米芾/行局部高频锐度，禁止无护栏全量上线。",
    "pixel_partial_1125k": "离线研究与第二阶段消融参照（不直接上线上量）：重点在黄庭坚/行（Ink-IoU .428）观察低噪像素局部监督潜力。",
}

# Tailored per-model, per-calligrapher visual + metric diagnosis for all 7 front candidates
VISUAL_NOTES = {
    "pair_110k_vae9k": [
        "Held“持/樂”瘦金神韵稳；VAE9k 把 Frag 从 2.47 压至 1.89，细节微滑须逐字抽检",
        "Seen“尋”内环清透；缺独立行书 Heldout，上线前须补样本",
        "Held“朗”结构齐整、IoU .342 领先；Frag .33 偏低，查细笔粘连",
        "修复 Seen“大”麻点；Held“乘”正极性利落，部分楷字稍欠墨",
        "Seen“此”与 Held“侯”笔意丰腴自然；Frag 1.17 为全槽最佳区间之一",
        "Seen“湖”与 Held“健”长撇舒展、IoU .406 稳健，极少噪点",
        "Seen“曰”与 Held“仕”厚重端庄；Frag 1.42 较原 VAE 更整洁",
        "Held“且”保留内腔留白；Seen“二”随源图略厚重，Frag 1.89 须复核",
        "Seen“夕”自然流畅；Held“來”连笔偏软（I .168），草法需专家盲评",
    ],
    "pair_110k": [
        "Seen“東/可/伐”精准；Held“持/樂”笔锋比 +9k 更锐，但细横易现断点（F 2.47）",
        "Seen“尋”收笔干净，飞白保留真实；缺 Heldout 验证面板",
        "较 100k IoU 暴涨（.279→.342），“朗”左右呼应端正，Frag .33 需查贴合",
        "Seen“大”右捺补实远胜 100k；Held“乘”清秀，注意轻度欠墨（M .79）",
        "Held“侯”结体稳健、粗细变化丰富；极少数长连笔偶有微断（F 1.40）",
        "Held“健”整字舒展，IoU .406 显著超越父点（.372），长锋少错笔",
        "Held“仕”立意稳定，Frag 1.81 高于 +9k（1.42），边缘保留更多原纸噪感",
        "Held“且”横间留白优于 96；Seen“二”上部笔势与原图接近（I .354）",
        "Seen“夕”飞白自然；Held“來”横钩完整度优于 50k，仍属低 IoU 盲评槽",
    ],
    "flux_full_100k": [
        "Held“持/樂”纤劲清雅，但细笔断口较多（F 2.91）且“穡”右部偶缺细丝",
        "Seen“尋”结构端正、飞白克制；无 Heldout 数据，须与 pair110 同步补测",
        "Seen“長”舒展但 Held“朗”IoU（.279）明显落后配对版（.342）",
        "缺陷样例：Seen“大”右捺内部出现干枯麻点；Held“乘”细部保持尚可",
        "Seen“此”与 Held“侯”丰润稳重，整体与 pair110 相近，碎片略多（1.53）",
        "Held“健”字内留白胜 96，但长横偶断（F 2.20），IoU .372 逊于配对版",
        "全线高分槽之一：Seen“曰”与 Held“仕”厚实稳健（IoU .342 全场领先）",
        "审美标杆样例：Held“且”字内留白通透、无粘连；Seen“二”干净略瘦",
        "Seen“夕”保留优雅干笔飞白；Held“來”下部稳健但偶多细叉（F 2.47）",
    ],
    "binary96_30k": [
        "不可用：Held“持”歪斜、“樂”失神、“穡”下部框崩塌（I .146），严禁路由",
        "该槽在 96 线未训练！Seen“尋”偏粗粘连，严禁路由王羲之/行",
        "Seen“長”笔势硬朗；Held“朗”月部内竖有微断，整体重心尚可（F 1.15）",
        "本模型强项：Held“乘”线条利落且 IoU（.248）高于主线；Seen“大”起收偏硬",
        "Held“侯”笔形生硬且周围伴大量散点碎墨（Frag 7.88），明显劣于主线",
        "严重退化槽：Held“健”右部崩碎成杂点（I .242, Frag 12.22），不可用",
        "Seen“曰”浓墨鲜明，但 Held“仕”背景及边缘噪点重（Frag 5.87）",
        "过墨典型：Held“且”粗重粘成黑块（SoftInk 1.27），字内留白尽失",
        "审美核心亮点：“夕/來”下行与回环简洁干练、无多余叉线（IoU .202）",
    ],
    "qwen_area_matched_115k_vae9k": [
        "完整度特征最明显：Held“持/樂”墨实少断（F 1.41, M .95），代价是细锋变粗（I .284）",
        "Seen“尋”未受宋楷回放过度干扰，结构稳（S .627）",
        "与其他槽同享回放，“朗”保持完整（I .335），Frag .33 须防过度贴合粘连",
        "Seen“大”饱满干净；Held“乘”较稳，偶见笔画边界微糊",
        "Held“侯”丰厚少断（Frag 1.20），笔势与 pair+9k 极为接近",
        "Held“健”清晰完整、IoU .406 与基线持平，极佳稳定性（F 1.41）",
        "Held“仕”组件全线最整洁（Frag 1.12），几乎无孤立碎点",
        "Held“且”整体稳妥，轻微增厚但仍守住内腔留白（M .94）",
        "Seen“夕”稳健；Held“來”上部交叉微粗，草书 IoU（.162）略低于基线",
    ],
    "freq_115k_vae9k": [
        "宋楷 Heldout 全场最高分（S .665 / I .337），“持/樂”清晰锐利，但仍含微断",
        "Seen“尋”轮廓清晰（S .626）；缺 Heldout 面板待补",
        "Held“朗”结构尚可（I .334），Frag .33 同需防细笔粘连",
        "较基线在“乘”略有下滑（I .218），墨量偏好偏厚（M .83）",
        "Held“侯”走势正常（S .498 / I .336），表现贴近 pair+9k",
        "严重警示例：Held“健”右部出现显著错笔畸变（偏像“佗”），不可盲信高频权重",
        "颜楷局部退化（I .322 < 基线 .337），Held“仕”偶见断续（F 1.80）",
        "Held“且”得分高（I .371），但 Seen“二”出现闭环框幻觉，须逐字审查",
        "Seen“夕”略生硬；Held“來”较稳（I .174 / F 1.80），非专项突破",
    ],
    "pixel_partial_1125k": [
        "Held“持/樂”锐利度与 IoU（.336）仅次 freq，但 Seen S（.811）较基线（.833）微降",
        "局部解冻保留了 Seen“尋”的细腻转折（S .626）",
        "Held“朗”端正稳健（I .336），Frag .30 为全线最低，须重点查黏连",
        "Seen“大”饱满干净；Held“乘”轻度欠墨（M .76），笔画较细",
        "Held“侯”组件控制好（F 1.22），相似度接近基线",
        "全场单项冠军槽：Held“健”笔画劲挺清晰，SSIM .610 / Ink-IoU .428 居全榜第一",
        "Held“仕”形态稳健（S .509），略瘦于 full100（I .328）",
        "Held“且”留白与锋芒兼备（I .360），极少多余杂笔",
        "Heldout LPIPS 贡献突出，但“來”结构 IoU .165 与基线持平，训练未满 115k",
    ],
}


def esc(value):
    replacements = {
        "\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&",
        "#": r"\#", "$": r"\$", "{": r"\{", "}": r"\}",
    }
    return "".join(replacements.get(ch, ch) for ch in str(value))


def short(name):
    if name in {"binary96_30k", "flux96_huaisu_20750", "flux96_huaisu_21000"}:
        return {"binary96_30k": "96 binary 30k", "flux96_huaisu_20750": "96 怀素 +750", "flux96_huaisu_21000": "96 怀素 +1000"}[name]
    return (
        name.replace("qwen_area_matched", "Qwen-area")
        .replace("qwen_topology", "Qwen-topo")
        .replace("flux_full", "full")
        .replace("std_envelope", "env")
        .replace("_vae9k", "+VAE9k")
        .replace("_1125k", " 112.5k")
        .replace("_115k", " 115k")
        .replace("_110k", " 110k")
        .replace("_103k", " 103k")
        .replace("_100k", " 100k")
        .replace("_50k", " 50k")
    )


def role_badge(role):
    if role in ("部署推荐",):
        return r"\badge{emeraldbg}{emerald}{" + esc(role) + "}"
    if role in ("首轮 A/B", "A/B 主基线"):
        return r"\badge{accentbg}{accent}{" + esc(role) + "}"
    if role in ("审美备选", "完整度 A/B", "专槽比较", "研究快照"):
        return r"\badge{amberbg}{amber}{" + esc(role) + "}"
    if role == "拒绝替换":
        return r"\badge{rosebg}{rose}{拒绝替换}"
    return r"\badge{rowalt}{slate}{" + esc(role) + "}"


def table(headers, rows, spec, zebra=True):
    prefix = r"\rowcolors{2}{rowalt}{white}" + "\n" if zebra else ""
    return prefix + "\n".join([
        r"\par\noindent\begin{tabularx}{\linewidth}{@{}" + spec + r"@{}}\toprule",
        " & ".join(r"\textbf{" + h + "}" for h in headers) + r" \\\midrule",
        *[" & ".join(row) + r" \\" for row in rows],
        r"\bottomrule\end{tabularx}\par",
    ])


def figure(path, width="\\linewidth"):
    return r"\par{\centering\includegraphics[width=" + width + r"]{assets/deployment/" + path + r"}\par}\vspace{1mm}"


def headline_table(names):
    rows = []
    for n in names:
        h = BY[n, "heldout_supported"]["metrics"]
        rows.append([
            esc(short(n)),
            f"{BY[n, 'train_sampler']['metrics']['ssim']:.4f}",
            *[f"{h[k]:.4f}" for k in ("ssim", "lpips", "ink_iou")],
            f"{h['frag_ratio']:.3f}",
            role_badge(ROLES[n]),
        ])
    return table(["配置", "Train S", "Held S", "Held L", "Held I", "Frag", "交付定位"], rows, "Xrrrrrl")


def catalog_page():
    rows = []
    for n in ORDER:
        c = CANDIDATES[n]
        source = n.removesuffix("_vae9k")
        method = METHODS[source].split("；")[0].split("。")[0]
        if c["vae"]:
            method = "同生成器权重 + 已发布 VAE9k（生成器 SHA 不变）"
        h = BY[n, "heldout_supported"]["metrics"]
        rows.append([
            r"\hyperref[ckpt:" + n + "]{" + esc(short(n)) + "}",
            esc(method),
            role_badge(ROLES[n]),
            f"{h['ssim']:.4f} / {h['ink_iou']:.4f}",
            f"{h['frag_ratio']:.2f}",
            r"p.\pageref{ckpt:" + n + "}",
        ])
    text = r"\clearpage\sectionbar[\badge{accentbg}{accent}{全量索引}]{全部 26 个 Checkpoint / VAE · 部署总目录与选型指引}"
    text += r"{\fontsize{8.2}{10.8}\selectfont 点击配置名直接跳转对应样例详情页；核心推荐与 A/B 候选前置（p.7--13），中间快照与负结果置于紧凑附录（p.31--40）。\textbf{26 配置 = 17 个 full-clean 生成器 + 6 个交叉 VAE9k + 3 个 96 旧线权重。}}"
    text += r"\vspace{1pt}{\fontsize{7.1}{8.7}\selectfont\renewcommand{\arraystretch}{0.99} " + table(
        ["Checkpoint / VAE", "方法摘要与谱系", "定位", "Held S / I", "Frag", "页"],
        rows,
        "p{37mm}X p{19mm}p{24mm}r r",
    ) + "}"
    text += r"""
\vspace{3pt}
\callout[按需求快速选型路线]{%
  \textbf{(1) 追求原生墨色与稳定结体：}用 \textbf{full 100k}；\textbf{(2) 追求全槽平衡、低碎裂与高墨重合：}进入 Track 1 比较 \textbf{pair 110k} vs \textbf{pair 110k+VAE9k}；%
  \textbf{(3) 追求怀素草书简洁笔势与浓墨风貌：}进入 Track 2 对比 \textbf{96 binary 30k}（禁用作宋楷/王行）；%
  \textbf{(4) 细笔完整度优先：}进入 Track 4 对比 \textbf{Qwen-area 115k+VAE9k}；\textbf{(5) 拒绝上线：}\texttt{clean57k / PatchGAN / raw Qwen-topo} 完整负结果仅作反面研究档案。%
}"""
    return text + "\n"


def atlas_pages():
    p_seen = r"""
\clearpage
\sectionbar[\badge{accentbg}{accent}{训练集真实拟合}]{跨模型视觉横评图集 I · 训练集 Seen 全 11 源图（同固定噪声）}
{\fontsize{8.2}{10.8}\selectfont 下图完整覆盖本交付包存档的 \textbf{全部 11 张训练集 Seen 源图}（涵盖全 9 位书法家槽，其中宋徽宗含“東/可/伐”三例），横向同噪并排展示 GT 与七大前置候选的真实拟合差异。}
\vspace{2pt}
\begin{center}\includegraphics[width=.88\linewidth]{assets/deployment/comparisons/atlas_seen_11.png}\end{center}
\vspace{-3pt}
\callout[Seen 图集关键对比要点]{%
  \textbf{(1) 宋徽宗“東/可/伐”：}FLUX 主线六配置在 Seen 均保持锐利瘦金起收笔，96 binary30k 笔画偏僵粗；%
  \textbf{(2) 王羲之/行“尋”：}96 未训练此槽，出现墨团粘连，主线均清透；%
  \textbf{(3) 欧阳询“大”：}\texttt{full100} 右捺现干枯麻点，\texttt{pair110} 及后续版完全补实；%
  \textbf{(4) 米芾“二”：}\texttt{freq115+9k} 出现闭环框幻觉，说明高频监督可改变局部结构先验。%
}
"""
    p_held = r"""
\clearpage
\sectionbar[\badge{emeraldbg}{emerald}{测试集真实泛化}]{跨模型视觉横评图集 II · 测试集 Heldout 全 10 源图（同固定噪声）}
{\fontsize{8.2}{10.8}\selectfont 下图完整覆盖 \textbf{全部 10 张 Heldout 源图}（覆盖 8 个支持槽，含宋徽宗“持/樂/穡”三难字；王羲之行缺失）。每行共享相同输入字形与评估噪声，直观体现各路线结构、墨量与碎裂取舍。}
\vspace{2pt}
\begin{center}\includegraphics[width=.99\linewidth]{assets/deployment/comparisons/atlas_heldout_10.png}\end{center}
\vspace{-2pt}
\callout[Heldout 图集关键对比要点]{%
  \textbf{(1) 宋徽宗“持/樂/穡”：}\texttt{96 binary30k} 发生严重走形与崩塌；\texttt{Qwen-area+9k} 最厚实但偏粗；\texttt{pair110+9k} 较稳；%
  \textbf{(2) 黄庭坚“健”：}\texttt{pixel112.5} 与 \texttt{pair110+9k} 极稳，\textbf{\texttt{freq115+9k} 右部错笔畸变}、96 碎裂；%
  \textbf{(3) 米芾“且”：}\texttt{full100/pair110} 保留内腔留白，96 黑块粘连；%
  \textbf{(4) 怀素“來”：}\texttt{96 binary30k} 笔势连接干净利落，欧楷“乘”全模型皆能从反极性原图正常生成。%
}
"""
    return p_seen + p_held


def risk_fallback(slot, m):
    if slot == "怀素/草":
        return "草书墨重合低，连笔结构须盲评"
    if slot == "宋徽宗/楷":
        return "细笔断点/减墨须逐字复核"
    if m["frag_ratio"] < 0.65:
        return "组件偏少，查缺笔与错误粘连"
    if m["soft_ink_ratio"] < 0.82:
        return "欠墨突出，形似分不能独立验收"
    if m["frag_ratio"] > 1.6:
        return "组件偏多，查断笔与合法分笔"
    if m["ssim"] < 0.51:
        return "Heldout 形似偏弱，查内部安排"
    return "此槽较稳；仍需风格与笔画盲评"


def front_candidate_page(n):
    c = CANDIDATES[n]
    source = n.removesuffix("_vae9k")
    method = METHODS[source] + (
        " 仅推理更换 VAE9k（9k 发布与末 9,150 步日志已验证，10k completion 未核实）。" if c["vae"] else ""
    )
    reference = "pair_110k" if n in LEGACY else (source if c["vae"] else ("flux_full_100k" if c["step"] <= 110000 else "pair_110k"))
    train, held = BY[n, "train_sampler"]["slot_metrics"], BY[n, "heldout_supported"]["slot_metrics"]
    tg, hg = BY[n, "train_sampler"]["metrics"], BY[n, "heldout_supported"]["metrics"]
    rows = []
    for idx, slot in enumerate(SLOTS):
        if slot not in held:
            note = VISUAL_NOTES[n][idx] if n in VISUAL_NOTES else ("旧线该槽未训练；无 Heldout" if n in LEGACY else "只有 Seen；缺独立行书评测")
            rows.append([esc(slot), f"{train[slot]['ssim']:.3f}", "--", "--", "--", note])
            continue
        m = held[slot]
        delta = m["ink_iou"] - BY[reference, "heldout_supported"]["slot_metrics"][slot]["ink_iou"]
        note = VISUAL_NOTES[n][idx] if n in VISUAL_NOTES else risk_fallback(slot, m)
        rows.append([
            esc(slot),
            f"{train[slot]['ssim']:.3f}",
            f"{m['ssim']:.3f}/{m['ink_iou']:.3f}",
            f"{m['frag_ratio']:.2f}/{m['soft_ink_ratio']:.2f}",
            f"{delta:+.3f}",
            note,
        ])
    status = "局部解冻原子快照" if n == "pixel_partial_1125k" else ("旧线存档权重" if n in LEGACY else "完整生成器/VAE 组合")
    identifier = "SHA " + c["sha256"][:12] if c["sha256"] else "metaSHA " + c["metadata_sha256"][:12]
    ab_text = AB_FIT.get(n, "")
    header = (
        r"\clearpage\sectionbar[" + role_badge(ROLES[n]) + r"]{" + esc(short(n)) + r"}\label{ckpt:" + n + "}\n"
    )
    summary_box = (
        r"\begin{tcolorbox}[enhanced,colback=accentbg,colframe=accent,boxrule=0pt,leftrule=2.5pt,arc=1.5pt,left=6pt,right=6pt,top=3.5pt,bottom=3.5pt,before skip=1pt,after skip=3pt]"
        r"\fontsize{7.9}{10.3}\selectfont"
        r"\textbf{\color{ink}谱系与方法：}" + esc(method) + r"\par"
        r"\textbf{\color{ink}总体表现：}" + esc(EFFECTS[n]) + r"\par"
        + (r"\textbf{\color{accent}适用 A/B 赛道：}" + esc(ab_text) + r"\par" if ab_text else "")
        + r"{\color{slate}\textbf{身份与全局快照：}" + esc(status) + r" $\cdot$ " + esc(identifier)
        + f" $\\cdot$ Seen S/I={tg['ssim']:.4f}/{tg['ink_iou']:.4f} $\\cdot$ Held S/L/I={hg['ssim']:.4f}/{hg['lpips']:.4f}/{hg['ink_iou']:.4f}（Frag {hg['frag_ratio']:.3f}，逐槽 $\\Delta$I 对比 {esc(short(reference))}）}}"
        r"\end{tcolorbox}"
    )
    tbl = r"{\fontsize{7.4}{9.2}\selectfont\renewcommand{\arraystretch}{1.04}" + table(
        ["书家/书体", "Train S", "Held S/I", "Frag/墨量", r"$\Delta$I", "逐书家真实表现与风险判断"],
        rows,
        "p{18mm}r p{21mm}p{20mm}r X",
    ) + "}"
    imgs = (
        r"\vspace{2pt}{\fontsize{7.9}{10}\selectfont\textbf{\color{ink}Seen 训练集 9 槽真实输出}（左 GT / 右模型，同源同噪）：}"
        + figure(f"sheets/{n}/train_sampler.png", "0.76\\linewidth")
        + r"{\fontsize{7.9}{10}\selectfont\textbf{\color{ink}Heldout 测试集 8 槽真实输出}（王羲之行缺失，同源同噪）：}"
        + figure(f"sheets/{n}/heldout_supported.png", "0.76\\linewidth")
    )
    return header + summary_box + tbl + imgs


def appendix_card_2up(n):
    c = CANDIDATES[n]
    source = n.removesuffix("_vae9k")
    method = METHODS[source] + ("（换装 VAE9k）" if c["vae"] else "")
    tg = BY[n, "train_sampler"]["metrics"]
    hg = BY[n, "heldout_supported"]["metrics"]
    held = BY[n, "heldout_supported"]["slot_metrics"]
    identifier = "SHA " + c["sha256"][:12] if c["sha256"] else "metaSHA " + c["metadata_sha256"][:12]
    # Compact 8-slot summary ribbon
    slot_cells = " $\\cdot$ ".join(
        f"\\textbf{{{SLOT_SHORT[s]}}} {held[s]['ink_iou']:.2f}/F{held[s]['frag_ratio']:.1f}"
        for s in SLOTS if s in held
    )
    card = (
        r"\begin{tcolorbox}[enhanced,colback=white,colframe=rulegray,boxrule=0.5pt,arc=2pt,left=6pt,right=6pt,top=4pt,bottom=4pt,before skip=2pt,after skip=3pt]"
        r"{\fontsize{10}{12}\selectfont\bfseries\color{ink}" + esc(short(n)) + r"}\label{ckpt:" + n + r"}\hfill" + role_badge(ROLES[n]) + r"\par\vspace{1.5pt}"
        r"{\fontsize{7.6}{9.8}\selectfont\textbf{方法：}" + esc(method) + r"\;\textbf{评价：}" + esc(EFFECTS[n]) + r"\par"
        r"{\color{slate}\textbf{全局：}" + esc(identifier) + f" $\\cdot$ Train S={tg['ssim']:.4f} $\\cdot$ Held S/L/I={hg['ssim']:.4f}/{hg['lpips']:.4f}/{hg['ink_iou']:.4f} $\\cdot$ Frag={hg['frag_ratio']:.3f} $\\cdot$ 墨量={hg['soft_ink_ratio']:.3f}" + r"}\par"
        r"{\color{ink}\textbf{分槽 (I/F)：}" + slot_cells + r"}}\par\vspace{2.5pt}"
        r"{\centering\includegraphics[width=\linewidth]{assets/deployment/sheets_2up/" + n + r".png}\par}"
        r"\end{tcolorbox}"
    )
    return card


def appendix_pages():
    rest = [n for n in ORDER if n not in FRONT]
    blocks = []
    for idx in range(0, len(rest), 3):
        grp = rest[idx:idx + 3]
        if len(grp) >= 2:
            tag = f"第 {idx // 3 + 1} 组"
            header = r"\clearpage\sectionbar[\badge{rowalt}{slate}{" + tag + r"}]{附录 · 中间快照与负结果对照（3-up 紧凑档案）}"
            cards = "\n\\vspace{1pt}\n".join(appendix_card_2up(item) for item in grp)
            blocks.append(header + "\n" + cards)
        else:
            header = r"\clearpage\sectionbar[\badge{rowalt}{slate}{末项与索引}]{附录末项 · 96 怀素 +1000 与交付包文件索引}"
            blocks.append(header + "\n" + appendix_card_2up(grp[0]) + "\n\\vspace{4pt}\n" + (DEST / "source/delivery.tex").read_text(encoding="utf-8"))
    if len(rest) % 3 != 1:
        blocks.append(r"\clearpage\sectionbar{交付包索引 · 文档、指标与离线复现}" + (DEST / "source/delivery.tex").read_text(encoding="utf-8"))
    return "\n".join(blocks)


def metric_table(panel, names):
    rows = []
    for n in names:
        r = BY[n, panel]
        m = r["metrics"]
        rows.append([
            esc(short(n)),
            *[f"{m[k]:.4f}" for k in ("ssim", "lpips", "ink_ssim", "ink_iou", "skel_iou")],
            *[f"{m[k]:.3f}" for k in ("frag_ratio", "soft_ink_ratio", "hole_pred")],
            f"{r['near_blank_rate']:.4f}",
        ])
    return r"{\fontsize{6.6}{8.1}\selectfont\setlength{\tabcolsep}{2.2pt}\renewcommand{\arraystretch}{0.96} " + table(
        ["配置", "SSIM", "LPIPS", "InkS", "InkI", "SkelI", "Frag", "墨量", "孔洞", "空白"],
        rows,
        "Xrrrrrrrrr",
    ) + "}"


def style_experiment_tex(raw_tex):
    """Upgrade legacy section/subsection/warning macros inside source/experiments/* to styled cards."""
    text = raw_tex
    text = re.sub(r"\\clearpage\\section\*\{([^}]*)\}", r"\\clearpage\\sectionbar{\1}", text)
    text = re.sub(r"\\subsection\*\{([^}]*)\}", r"\\subhead{\1}", text)
    text = re.sub(r"\\warning\{", r"\\warning[实验边界]{", text)
    text = text.replace(r"\begin{center}\begin{tabularx}", r"\rowcolors{2}{rowalt}{white}\begin{center}\begin{tabularx}")
    return text


def experiment_chapters():
    return (DEST / "source/experiments_concise.tex").read_text(encoding="utf-8")


def legacy_chapter():
    rows = []
    for n in LEGACY:
        delta = next(d for d in SUMMARY["paired_deltas_vs_pair110"] if d["candidate"] == n and d["panel"] == "heldout_supported")
        values = []
        for metric in ("ink_iou", "lpips", "frag_ratio"):
            ci = delta["bootstrap95"][metric]
            values.append(f"{delta['metrics'][metric]:+.4f} [{ci['low']:+.4f},{ci['high']:+.4f}]")
        rows.append([esc(short(n)), *values])
    text = (DEST / "source/legacy96.tex").read_text(encoding="utf-8")
    text = text.replace("@@LEGACY_METRICS@@", headline_table(LEGACY + ["pair_110k", "pair_110k_vae9k"]))
    return text.replace(
        "@@LEGACY_DELTAS@@",
        table(["相对 pair110", "ΔInk-IoU [95\\% CI]", "ΔLPIPS [95\\% CI]", "ΔFrag [95\\% CI]"], rows, "p{28mm}XXX"),
    )


def evidence_and_identity_pages():
    # Page A: Paired CI table + Paired Intervals chart
    delta_rows = []
    for n in ("pair_110k_vae9k", "pixel_partial_1125k", "qwen_area_matched_115k_vae9k"):
        d = next(r for r in SUMMARY["paired_deltas_vs_pair110"] if r["candidate"] == n and r["panel"] == "heldout_supported")
        for k in ("ssim", "lpips", "ink_iou", "skel_iou", "frag_ratio", "soft_ink_ratio"):
            ci = d["bootstrap95"][k]
            delta_rows.append([esc(short(n)), esc(k), f"{d['metrics'][k]:+.5f}", f"[{ci['low']:+.5f}, {ci['high']:+.5f}]"])
    p_ci = (
        r"\clearpage\sectionbar[\badge{accentbg}{accent}{统计学证据}]{配对 Bootstrap 95\% 置信区间与多指标权衡}"
        r"{\fontsize{8}{10.5}\selectfont 按书家/书体分层、以 \texttt{source\_img\_id} 为簇聚合两次噪声并做 3,000 次重抽样。区间仅反映当前面板源图抽样波动，不含第二训练 seed、新作品来源或线上分布变化；区间跨零代表未证明优势而非等效。}"
        + r"\vspace{2pt}{\fontsize{7.6}{9.6}\selectfont "
        + table(["相对原 VAE pair110", "指标", "配对差值", r"95\% 置信区间"], delta_rows, "X l r l")
        + "}"
        + figure("charts/paired_intervals.png", "0.95\\linewidth")
    )

    # Page B: Metric Ranks Heatmap (with compact summary commentary)
    p_rank = (
        r"\clearpage\sectionbar[\badge{rowalt}{ink}{多维权衡}]{26 配置多指标按方向独立名次矩阵（Heldout 308 输出）}"
        + figure("charts/metric_ranks.png", "0.86\\linewidth")
        + r"\callout[名次矩阵读图提示]{每列独立排序（1 最好；绿优红差）：SSIM/Ink-IoU/Skel-IoU 降序，LPIPS 升序，Frag 与墨量按距 1.0 绝对距离升序。仅用于识别权衡——例如 \texttt{Qwen-area+9k} 压低 $|$Frag$-1|$ 至第 1 名同时 LPIPS 排 17；\texttt{96 binary30k} 严格骨架点值居第 1（区间跨零）而其他项垫底，必须结合真图而非单一排位选型。}"
    )

    # Page C: Full 26-Config Seen & Heldout tables side/stacked cleanly!
    p_metrics = (
        r"\clearpage\sectionbar[\badge{accentbg}{accent}{全量量化榜}]{全量 26 配置指标汇总 · Seen 训练集 (400) 与 Heldout 测试集 (308)}"
        r"\subhead{一、训练集采样面板（Seen：200 源图 $\times$ 2 噪声 = 400 输出/配置，按生产加权分布抽样）}"
        + metric_table("train_sampler", ORDER)
        + r"\vspace{4pt}\subhead{二、测试集支持槽面板（Heldout：154 源图 $\times$ 2 噪声 = 308 输出/配置，8/9 槽，王羲之行缺失）}"
        + metric_table("heldout_supported", ORDER)
        + r"\vspace{2pt}{\fontsize{7.5}{9.8}\selectfont\color{slate}\textbf{支持分布：}Seen 含宋楷29、王行23、王楷29、欧楷25、苏行23、黄行10、颜楷29、米行15、怀草17；表按前部优先+附录顺序排列，不作单一综合排行。}"
    )

    # Page D: Identity Registry (17 Generator SHAs + VAE9k + Contract + OOD 92)
    identity_rows = []
    seen = set()
    for c in MANIFEST["candidates"]:
        identity = c["sha256"] or c["metadata_sha256"]
        if identity in seen or c["name"] in LEGACY:
            continue
        seen.add(identity)
        run = c["checkpoint"].split("/runs/")[1].split("/checkpoints/")[0]
        identity_rows.append([esc(short(c["name"])), r"\path{" + run + "}", str(c["step"]), c["sha256"][:12]])
    p_id = (
        r"\clearpage\sectionbar[\badge{emeraldbg}{emerald}{资产冻结登记}]{交付身份 · 17 唯一生成器 SHA、VAE9k、推理合同与 OOD 面板}"
        r"{\fontsize{7.6}{9.7}\selectfont "
        + table(["生成器配置", r"run 目录（前缀 /root/Workspace/DiT/assets/flux-full/runs/）", "Step", "SHA 前 12 位"], identity_rows, "p{31mm}X r l")
        + "}"
        + r"\vspace{2pt}\callout[VAE9k 与不可变推理参数合同]{六个 \texttt{+VAE9k} 配置共用 \path{/root/Workspace/DiT/assets/flux-full/posttrain_1205/decoder_polish_10k/vae_0009000}（334,643,268 bytes；9k 发布与末 9,150 日志核实）。全线绑定 Top8 合同：\texttt{SF=0.17382337054525954, SHIFT=1.227033472576295, EMA, Heun50, CFG1, batch16}，严禁混入 Top10 的 \texttt{0.18215/0}。}"
        + r"\subhead{共同草书槽外面板（OOD：46 源图 $\times$ 2 噪声 = 92 输出/配置；宋草12、欧草7、王草13、米草7、黄草7）}"
        + metric_table("heldout_unsupported", [r["candidate"] for r in SUMMARY["records"] if r["panel"] == "heldout_unsupported"])
        + r"\vspace{2pt}{\fontsize{7.5}{9.8}\selectfont\color{slate}\textbf{OOD 解读边界：}上述 8 项均使用各自原默认 VAE；pair110+VAE9k 未跑此 OOD 面板。旧 96 binary 历史上曾训练部分上述草书槽，因此共同 OOD 分数不可用于新旧线性归因。}"
    )
    return p_ci + p_rank + p_metrics + p_id


def snapshot_records():
    groups = {
        "root": ["training.md", "ckpts.md", "1203.md", "Data.md", "Disk.md"],
        "125": ["docs/125/" + n for n in [
            "README.md", "01_STATUS_AND_RESULTS.md", "02_HUIZONG_ANALYSIS.md", "03_ATTRIBUTION_AND_NEXT.md",
            "04_PROVENANCE.md", "05_CLEAN57K_RESULTS_20261206.md", "06_SHARP_4ARM_QUEUE_20261206.md", "07_QWEN21_REPAIR_SCREEN_20261206.md",
        ]],
        "method": ["docs/method/" + n for n in [
            "README.md", "experiments.md", "experiment_ledger.csv", "evaluation_observations.csv", "source_links.csv",
        ]],
        "research": ["docs/method/research/" + n for n in [
            "results.md", "history.md", "objectives.md", "evaluation.md", "future_directions.md",
        ]],
        "evidence": ["docs/method/evidence/latest_posttrain_20261206.json", "tools/posttrain_1205_special/summarize_final_random_eval.py"],
        "legacy96": [
            "assets/remote96_eval_20261121/selected_manifest.json", "assets/remote96_eval_20261121/reports/protocol.json",
            "assets/remote96_eval_20261121/reports/ssim_all8.csv", "assets/remote96_eval_20261121/reports/lpips_all8.csv",
            "rescue_96_20261117/S4_binary_0030000.pt.done", "docs/handover/evaluation/spec.json",
        ],
    }
    files = []
    for group, sources in groups.items():
        directory = ROOT / "docs/125" if group == "125" else DEST / "records" / group
        directory.mkdir(parents=True, exist_ok=True)
        for source in sources:
            target = directory / Path(source).name
            if group != "125":
                shutil.copyfile(ROOT / source, target)
            record_path = (Path("../125") / target.name if group == "125"
                           else target.relative_to(DEST))
            files.append({"source": source, "snapshot": record_path.as_posix(), "bytes": target.stat().st_size})
    (DEST / "records/index.json").write_text(
        json.dumps({
            "date": "2026-12-07",
            "files": files,
            "boundary": "Documentation snapshots and canonical docs/125 references; original relative links resolve in repository, not necessarily inside snapshots. No raw checkpoints copied.",
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build():
    preamble = (DEST / "source/preamble.tex").read_text(encoding="utf-8")
    front = (DEST / "source/front.tex").read_text(encoding="utf-8")
    front = front.replace("@@HEADLINE@@", headline_table([
        "pair_110k_vae9k", "pair_110k", "flux_full_100k", "binary96_30k",
        "qwen_area_matched_115k_vae9k", "freq_115k_vae9k", "pixel_partial_1125k", "clean57_115k",
    ]))
    front = front.replace(
        "@@EVIDENCE_SCOPE@@",
        f"本报告整合 {len(BY)} 组同协议评测（{sum(r['n_generated'] for r in SUMMARY['records']):,} 输出）与固定 21 源图（11 Seen + 10 Heldout）。",
    )
    body = preamble + front
    body += (DEST / "source/ab_and_slots.tex").read_text(encoding="utf-8")
    body += catalog_page()
    body += atlas_pages()
    body += "".join(front_candidate_page(n) for n in FRONT)
    body += (DEST / "source/aesthetics.tex").read_text(encoding="utf-8")
    body += (DEST / "source/operations.tex").read_text(encoding="utf-8")
    body += (DEST / "source/history.tex").read_text(encoding="utf-8")
    body += experiment_chapters()
    body += legacy_chapter()
    body += evidence_and_identity_pages()
    body += appendix_pages()
    return body + r"\end{document}"


def main():
    snapshot_records()
    TEX.write_text(build(), encoding="utf-8")
    directory = ROOT / "tmp/pdfs/deployment/tex"
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["latexmk", "-xelatex", "-interaction=nonstopmode", "-halt-on-error", "-outdir=" + str(directory), TEX.name],
        cwd=DEST,
        check=True,
    )
    shutil.copyfile(directory / PDF.name, PDF)
    print(PDF, PDF.stat().st_size)


if __name__ == "__main__":
    main()
