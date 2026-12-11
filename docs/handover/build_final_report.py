"""Build the final Chinese checkpoint evaluation report and PDF."""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "docs/handover/assets/final_ckpt_eval"
FIG = ASSET / "figures"
OUT_HTML = ROOT / "docs/handover/FINAL_CHECKPOINT_EVALUATION_20261207.html"

summary = json.loads((ASSET / "metrics_summary.json").read_text(encoding="utf-8"))
manifest = json.loads((ASSET / "checkpoints_manifest.json").read_text(encoding="utf-8"))
panels = json.loads((ASSET / "panels_manifest.json").read_text(encoding="utf-8"))
notes = json.loads((FIG / "candidate_notes.json").read_text(encoding="utf-8"))
methods, effects = notes["methods"], notes["effects"]
records = summary["records"]
by = {(r["candidate"], r["panel"]): r for r in records}
candidates = manifest["candidates"]

METRICS = [
    ("ssim", "SSIM↑", 4),
    ("lpips", "LPIPS↓", 4),
    ("ink_iou", "Ink-IoU↑", 4),
    ("skel_iou", "Skel-IoU↑", 4),
    ("frag_ratio", "Frag≈1", 3),
    ("soft_ink_ratio", "SoftInk≈1", 3),
    ("hole_pred", "Hole↓", 4),
    ("near_blank_rate", "Blank↓", 3),
]


def esc(value):
    return html.escape(str(value))


def short(name):
    return name.replace("qwen_area_matched", "Qwen-area").replace("qwen_topology", "Qwen-topo").replace("_vae9k", "+VAE9k").replace("_1125k", " 112.5k").replace("_115k", " 115k").replace("_110k", " 110k").replace("_103k", " 103k").replace("_100k", " 100k").replace("_50k", " 50k")


def metric_table(panel, title):
    rows = [r for r in records if r["panel"] == panel]
    rows.sort(key=lambda r: (-r["metrics"]["ssim"], r["metrics"]["lpips"]))
    head = "".join(f"<th>{label}</th>" for _, label, _ in METRICS)
    body = []
    for r in rows:
        cells = []
        for key, _, digits in METRICS:
            value = r["near_blank_rate"] if key == "near_blank_rate" else r["metrics"][key]
            cells.append(f"<td>{value:.{digits}f}</td>")
        body.append(f"<tr><td class='left'>{esc(short(r['candidate']))}</td>{''.join(cells)}</tr>")
    return f"<h2>{esc(title)}</h2><table class='metrics'><thead><tr><th>Checkpoint</th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def candidate_page(c):
    name = c["name"]
    train = by[(name, "train_sampler")]
    held = by[(name, "heldout_supported")]
    method = methods[name]
    if name.endswith("_vae9k"):
        method = methods[name.removesuffix("_vae9k")] + " 推理时换用已发布的 decoder-polish VAE9k；不是新训练臂。"
    effect = effects[name]
    rows = []
    for label, r in [("Train sampler", train), ("Heldout supported", held)]:
        cells = "".join(f"<td>{(r['near_blank_rate'] if key == 'near_blank_rate' else r['metrics'][key]):.{digits}f}</td>" for key, _, digits in METRICS)
        rows.append(f"<tr><td class='left'>{label}</td>{cells}</tr>")
    head = "".join(f"<th>{label}</th>" for _, label, _ in METRICS)
    img = (FIG / f"ckpt_{name}.png").as_uri()
    return f"""
<section class='page candidate'>
  <h1>{esc(short(name))} <span class='muted'>· step {c['step']}</span></h1>
  <p><b>训练/推理方法：</b>{esc(method)}</p>
  <p><b>效果特点：</b>{esc(effect)}</p>
  <table class='metrics compact'><thead><tr><th>Panel</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>
  <div class='candidate-body'><img src='{img}'/><div class='path'>
    <b>Checkpoint</b><br/>{esc(c['checkpoint'])}<br/><br/>
    <b>SHA256</b><br/><code>{esc(c['sha256'])}</code><br/><br/>
    <b>VAE</b><br/>{esc(c['vae'] or 'checkpoint default')}
  </div></div>
</section>"""


def build_html():
    train_count = panels["panels"]["train_sampler"]["rows"]
    held_count = panels["panels"]["heldout_supported"]["rows"]
    ood_count = panels["panels"]["heldout_unsupported"]["rows"]
    total_generated = train_count * len(candidates) + held_count * len(candidates) + ood_count * 5
    pair9 = by[("pair_110k_vae9k", "heldout_supported")]
    pixel = by[("pixel_partial_1125k", "heldout_supported")]
    qarea9 = by[("qwen_area_matched_115k_vae9k", "heldout_supported")]
    delta9 = next(r for r in summary["paired_deltas_vs_pair110"] if r["candidate"] == "pair_110k_vae9k" and r["panel"] == "heldout_supported")
    delta_pixel = next(r for r in summary["paired_deltas_vs_pair110"] if r["candidate"] == "pixel_partial_1125k" and r["panel"] == "heldout_supported")
    delta_qarea = next(r for r in summary["paired_deltas_vs_pair110"] if r["candidate"] == "qwen_area_matched_115k_vae9k" and r["panel"] == "heldout_supported")

    def delta_text(d, key, digits=4):
        return f"{d['metrics'][key]:+.{digits}f} [{d['bootstrap95'][key]['low']:+.{digits}f}, {d['bootstrap95'][key]['high']:+.{digits}f}]"

    candidate_sections = "".join(candidate_page(c) for c in candidates)
    return f"""<!doctype html>
<html lang='zh-CN'><head><meta charset='utf-8'/><title>最终 Checkpoint 部署评估</title>
<style>
@page {{ size: A4; margin: 13mm 12mm 14mm 12mm; @bottom-center {{ content: counter(page); font-size: 8pt; color: #777; }} }}
* {{ box-sizing: border-box; }}
body {{ font-family: 'Microsoft YaHei', 'SimHei', sans-serif; color: #1f2937; font-size: 9.2pt; line-height: 1.42; }}
h1 {{ font-size: 20pt; color: #102a43; margin: 0 0 8px; }}
h2 {{ font-size: 14pt; color: #102a43; margin: 14px 0 7px; }}
h3 {{ font-size: 11pt; color: #243b53; margin: 10px 0 5px; }}
p {{ margin: 5px 0; }}
ul, ol {{ margin: 5px 0 7px 18px; padding: 0; }}
li {{ margin: 2px 0; }}
.page {{ break-before: page; }}
.cover {{ height: 255mm; display: flex; flex-direction: column; justify-content: center; }}
.cover h1 {{ font-size: 30pt; }}
.cover .subtitle {{ font-size: 15pt; color: #486581; margin-top: 10px; }}
.cover .decision {{ margin-top: 26px; padding: 16px; border-left: 5px solid #2f855a; background: #f0fff4; font-size: 12pt; }}
.callout {{ padding: 10px 12px; background: #ebf8ff; border-left: 4px solid #3182ce; margin: 8px 0; }}
.warn {{ padding: 10px 12px; background: #fffaf0; border-left: 4px solid #dd6b20; margin: 8px 0; }}
.good {{ padding: 10px 12px; background: #f0fff4; border-left: 4px solid #2f855a; margin: 8px 0; }}
.bad {{ padding: 10px 12px; background: #fff5f5; border-left: 4px solid #c53030; margin: 8px 0; }}
table {{ border-collapse: collapse; width: 100%; margin: 6px 0 10px; font-size: 8pt; }}
th, td {{ border: 1px solid #cbd5e0; padding: 4px 5px; text-align: right; }}
th {{ background: #edf2f7; color: #102a43; }}
td.left, th.left {{ text-align: left; }}
.metrics {{ font-size: 7.2pt; }}
.metrics.compact {{ font-size: 6.8pt; }}
.muted {{ color: #718096; font-weight: normal; }}
.figure {{ width: 100%; margin: 6px 0; }}
.figure img {{ max-width: 100%; max-height: 215mm; display: block; margin: auto; }}
.caption {{ font-size: 8pt; color: #4a5568; margin-top: 3px; }}
.candidate h1 {{ font-size: 17pt; }}
.candidate-body {{ display: flex; gap: 10px; align-items: flex-start; margin-top: 8px; }}
.candidate-body img {{ width: 62mm; max-height: 178mm; object-fit: contain; border: 1px solid #cbd5e0; }}
.path {{ flex: 1; font-size: 7.6pt; word-break: break-all; color: #4a5568; }}
code {{ font-family: Consolas, monospace; font-size: 7pt; }}
.two {{ display: flex; gap: 12px; }}
.two > div {{ flex: 1; }}
.small {{ font-size: 8pt; color: #4a5568; }}
</style></head><body>

<section class='page cover'>
  <div class='subtitle'>面向部署的 Checkpoint 最终评估 · 2026-12-07</div>
  <h1>训练集采样 + Heldout 双面板<br/>全量推理评测与失败归因</h1>
  <p class='subtitle'>23 个模型/VAE 候选 · 17 个唯一权重 · 51 组评测 · {total_generated:,} 张生成图</p>
  <div class='decision'><b>部署首选：pair110 + VAE9k。</b><br/>它是完整训练终点中综合最均衡的选择：训练采样 SSIM 第一，heldout SSIM 第二且 Ink-IoU 第一，Frag 明显下降；代价是 LPIPS 比原 VAE 的 pair110 略升。</div>
  <p class='small'>评估完成：2026-12-07 02:39 +0800。GPU 已空闲。本报告同时覆盖训练采样拟合、heldout 泛化、未训练槽位外推、跨 VAE 推理与逐 checkpoint 视觉复核。</p>
</section>

<section class='page'>
  <h1>1. 最终结论</h1>
  <div class='good'><b>推荐默认部署：pair110 + VAE9k。</b> Train SSIM {by[('pair_110k_vae9k','train_sampler')]['metrics']['ssim']:.4f}（第一），heldout SSIM {pair9['metrics']['ssim']:.4f}（第二），heldout Ink-IoU {pair9['metrics']['ink_iou']:.4f}（第一），Frag {pair9['metrics']['frag_ratio']:.3f}（较 pair110 明显下降）。</div>
  <table class='metrics'><thead><tr><th>候选</th><th>Train SSIM</th><th>Heldout SSIM</th><th>Heldout LPIPS</th><th>Heldout Ink-IoU</th><th>Heldout Frag</th><th>Heldout SoftInk</th><th>定位</th></tr></thead><tbody>
  <tr><td class='left'>pair110 + VAE9k</td><td>{by[('pair_110k_vae9k','train_sampler')]['metrics']['ssim']:.4f}</td><td>{pair9['metrics']['ssim']:.4f}</td><td>{pair9['metrics']['lpips']:.4f}</td><td>{pair9['metrics']['ink_iou']:.4f}</td><td>{pair9['metrics']['frag_ratio']:.3f}</td><td>{pair9['metrics']['soft_ink_ratio']:.3f}</td><td class='left'>综合部署首选</td></tr>
  <tr><td class='left'>pixel partial 112.5k</td><td>{by[('pixel_partial_1125k','train_sampler')]['metrics']['ssim']:.4f}</td><td>{pixel['metrics']['ssim']:.4f}</td><td>{pixel['metrics']['lpips']:.4f}</td><td>{pixel['metrics']['ink_iou']:.4f}</td><td>{pixel['metrics']['frag_ratio']:.3f}</td><td>{pixel['metrics']['soft_ink_ratio']:.3f}</td><td class='left'>指标候选，但训练未完整跑完</td></tr>
  <tr><td class='left'>Qwen-area 115k + VAE9k</td><td>{by[('qwen_area_matched_115k_vae9k','train_sampler')]['metrics']['ssim']:.4f}</td><td>{qarea9['metrics']['ssim']:.4f}</td><td>{qarea9['metrics']['lpips']:.4f}</td><td>{qarea9['metrics']['ink_iou']:.4f}</td><td>{qarea9['metrics']['frag_ratio']:.3f}</td><td>{qarea9['metrics']['soft_ink_ratio']:.3f}</td><td class='left'>完整度优先备选</td></tr>
  <tr><td class='left'>pair110（原 VAE）</td><td>{by[('pair_110k','train_sampler')]['metrics']['ssim']:.4f}</td><td>{by[('pair_110k','heldout_supported')]['metrics']['ssim']:.4f}</td><td>{by[('pair_110k','heldout_supported')]['metrics']['lpips']:.4f}</td><td>{by[('pair_110k','heldout_supported')]['metrics']['ink_iou']:.4f}</td><td>{by[('pair_110k','heldout_supported')]['metrics']['frag_ratio']:.3f}</td><td>{by[('pair_110k','heldout_supported')]['metrics']['soft_ink_ratio']:.3f}</td><td class='left'>稳定 baseline</td></tr>
  </tbody></table>
  <h3>相对 pair110 的 heldout 配对差值</h3>
  <table class='metrics'><thead><tr><th>候选</th><th>ΔSSIM</th><th>ΔLPIPS</th><th>ΔInk-IoU</th><th>ΔFrag</th><th>ΔSoftInk</th></tr></thead><tbody>
  <tr><td class='left'>pair110 + VAE9k</td><td>{delta_text(delta9,'ssim')}</td><td>{delta_text(delta9,'lpips')}</td><td>{delta_text(delta9,'ink_iou')}</td><td>{delta_text(delta9,'frag_ratio')}</td><td>{delta_text(delta9,'soft_ink_ratio')}</td></tr>
  <tr><td class='left'>pixel partial 112.5k</td><td>{delta_text(delta_pixel,'ssim')}</td><td>{delta_text(delta_pixel,'lpips')}</td><td>{delta_text(delta_pixel,'ink_iou')}</td><td>{delta_text(delta_pixel,'frag_ratio')}</td><td>{delta_text(delta_pixel,'soft_ink_ratio')}</td></tr>
  <tr><td class='left'>Qwen-area 115k + VAE9k</td><td>{delta_text(delta_qarea,'ssim')}</td><td>{delta_text(delta_qarea,'lpips')}</td><td>{delta_text(delta_qarea,'ink_iou')}</td><td>{delta_text(delta_qarea,'frag_ratio')}</td><td>{delta_text(delta_qarea,'soft_ink_ratio')}</td></tr>
  </tbody></table>
  <div class='warn'><b>边界：</b>pixel partial 的 SSIM/LPIPS 点估计略好，但训练在 113,890 中断，只有 112.5k 原子 checkpoint；不能把中断臂当最终默认。Qwen-area 的 Frag 最接近 1、墨量较高，但 SSIM/LPIPS/Ink-IoU 仍低于 pair110+VAE9k，适合“完整度优先”的明确业务场景，而不是通用默认。</div>
</section>

<section class='page'>
  <h1>2. 评测合同与数据划分</h1>
  <h2>2.1 推理合同</h2>
  <ul>
    <li>全部使用 EMA、Heun 50 步、CFG=1.0、eval batch=16；同一批候选共享同一组逐样本 Gaussian noise seed。</li>
    <li>每个训练采样/heldout 样本使用 2 个固定噪声 replicate，报告其加权均值与字符簇 bootstrap 区间。</li>
    <li>GT 只用于评分，不把真实 latent 喂给采样器；条件来自 STD-soft 字形、书家与书体标签。</li>
    <li>原始 VAE 与已发布的 decoder-polish VAE9k 分开列为不同部署候选，不混排。</li>
  </ul>
  <h2>2.2 Train sampler 面板</h2>
  <p>从 124,486 行 full-clean 训练 CSV 中，按实际 <code>WeightedPairEpochSampler(batch=512, pair_fraction=0.25, seed=90)</code> 的经验分布做 200 次有放回采样，再复制为 2 个噪声，共 <b>{train_count}</b> 张/候选。它模拟训练时的真实采样混合，但本质是 <b>in-sample 拟合诊断</b>，不是泛化集。</p>
  <h2>2.3 Heldout supported 面板</h2>
  <p>使用历史 <code>eval_test200.csv</code> 中全部 154 个“书家×书体槽在 full-clean 中出现过”的样本，覆盖 8 个槽；每图 2 个噪声，共 <b>{held_count}</b> 张/候选。跨槽权重按生产采样概率重归一化，槽内均匀。该面板与训练 ID 不重叠，但<b>已被历史实验反复使用</b>，因此只能称 heldout/开发验证，不能称未触碰的独立终测。</p>
  <h2>2.4 Heldout unsupported / OOD</h2>
  <p>另有 46 个未训练书家×书体槽样本（宋徽宗草、欧阳询草、王羲之草、米芾草、黄庭坚草），每图 2 个噪声，共 <b>{ood_count}</b> 张；只对 5 个关键候选运行，单独报告，不参与默认部署排名。</p>
  <div class='callout'><b>规模：</b>23 个模型/VAE 候选，17 个唯一 checkpoint 文件；51 组 panel-candidate 评测，共生成 {total_generated:,} 张图。训练与 heldout 都覆盖，且保留逐样本 CSV、PNG、噪声 seed、checkpoint SHA 与 VAE 身份。</div>
</section>

<section class='page'>
  <h1>3. 指标如何解读</h1>
  <table class='metrics'><thead><tr><th>指标</th><th>方向</th><th>部署含义</th><th>注意</th></tr></thead><tbody>
  <tr><td class='left'>SSIM</td><td>↑</td><td>整体结构与灰度相似</td><td>大面积白底会抬高分数，必须结合墨量</td></tr>
  <tr><td class='left'>LPIPS</td><td>↓</td><td>感知结构/细节差异</td><td>不直接等于人类审美</td></tr>
  <tr><td class='left'>Ink-IoU</td><td>↑</td><td>预测墨迹与 GT 墨迹的重合</td><td>对位移敏感</td></tr>
  <tr><td class='left'>Skel-IoU</td><td>↑</td><td>严格骨架一致性</td><td>1px 错位也会明显扣分</td></tr>
  <tr><td class='left'>Frag</td><td>≈1</td><td>预测/GT 连通组件数比</td><td><b>不是越低越好</b>；过低可能错误粘连</td></tr>
  <tr><td class='left'>SoftInk</td><td>≈1</td><td>软墨量相对 GT 的校准</td><td>过低=欠墨，过高=过墨/变粗</td></tr>
  <tr><td class='left'>Hole</td><td>↓</td><td>内部孔洞比例</td><td>需与 GT 孔洞一起看</td></tr>
  <tr><td class='left'>Near-blank</td><td>↓</td><td>近空白输出比例</td><td>部署硬失败信号</td></tr>
  </tbody></table>
  <h2>3.1 训练—heldout 泛化差距</h2>
  <div class='figure'><img src='{(FIG/'train_heldout_gap.png').as_uri()}'/><div class='caption'>训练采样 SSIM 与 heldout SSIM 的对应关系。点越靠近对角线，训练收益越容易迁移；本批候选整体差距较大，说明 eval 面板仍明显难于训练采样。</div></div>
  <h2>3.2 Heldout 指标排名热图</h2>
  <div class='figure'><img src='{(FIG/'heldout_metric_rank_heatmap.png').as_uri()}'/><div class='caption'>每个指标单独排名；Frag 与 SoftInk 使用偏离 1 的绝对误差。热图用于找权衡，不把 rank 平均冒充单一总榜。</div></div>
</section>

<section class='page'>
  <h1>4. Train sampler 全量排行榜</h1>
  <p class='small'>200 次生产分布采样 × 2 噪声 = 400 张/候选。该表衡量拟合与训练分布稳定性，不代表泛化。</p>
  {metric_table('train_sampler', 'Train sampler 指标')}
</section>

<section class='page'>
  <h1>5. Heldout supported 全量排行榜</h1>
  <p class='small'>154 个 heldout 图 × 2 噪声 = 308 张/候选；跨槽按生产概率加权。这是本报告默认部署排名的主面板。</p>
  {metric_table('heldout_supported', 'Heldout supported 指标')}
</section>

<section class='page'>
  <h1>6. 重点候选的分槽表现</h1>
  <div class='figure'><img src='{(FIG/'top_candidates_slot_heatmap.png').as_uri()}'/><div class='caption'>pair110、pair110+VAE9k、pixel partial、FFT+VAE9k、Qwen-area+VAE9k、Qwen-topology 112.5k 的分槽指标。整体均值可能掩盖单一槽退化。</div></div>
  <h2>6.1 Heldout unsupported / OOD 诊断</h2>
  {metric_table('heldout_unsupported', '未训练槽位外推（仅 5 个候选）')}
  <div class='warn'><b>OOD 不能直接排部署名次。</b> Qwen-topology 115k 的 SSIM 点估计最高，但 near-blank 达 7.6%，说明部分请求直接失败；PatchGAN 的 Frag 6.59、SoftInk 0.64，明显崩溃。Qwen-area 与 pair110 的 OOD near-blank 较低，但样本量只有 46 图，只能作为风险提示。</div>
</section>

<section class='page'>
  <h1>7. 失败臂与重点候选的配对差值</h1>
  <div class='figure'><img src='{(FIG/'paired_deltas_vs_pair110.png').as_uri()}'/><div class='caption'>相对 pair110 的 heldout 配对差值；误差棒为 3,000 次分层字符簇 bootstrap 95% 区间。SSIM/Ink-IoU/Skel 越高越好，LPIPS/Frag/SoftInk 误差越低越好。</div></div>
  <h2>7.1 为什么后训练会变差</h2>
  <ol>
    <li><b>clean57k：数据分布与目标纹理同时改变。</b> 57k 不是 124k 的等分布子集，restoration_v2 目标本身减墨 21–28% 且带干枯孔洞；全模型续训把这种分布学进输出。Ink-IoU、Frag、SoftInk 同步恶化，训练 loss 下降不能救回评测。</li>
    <li><b>PatchGAN：对抗/感知目标放大坏纹理。</b> 在同样的 clean57k 目标上加入 LPIPS + PatchGAN，输出更淡、更碎；Frag 2.05–2.23、SoftInk 0.77–0.78，是本组最严重退化之一。</li>
    <li><b>FFT 高频 FM：优化了高频，却没优化部署质量。</b> SSIM/LPIPS 没有稳定收益，Frag 也未改善；高频权重可能只改变了边缘噪声，而非笔画拓扑。</li>
    <li><b>Qwen 拓扑闭合：监督信号本身在改字。</b> 全量 1,980 张 Qwen 目标平均只保留约 25% 原 GT 墨迹，结构保持仅 4.4%；训练忠实学到了重绘、缺墨和细印刷体风格。</li>
    <li><b>面积匹配只校准总墨量，不修复拓扑。</b> Qwen-area 明显改善 Frag 与墨量，证明“粗细/墨量不对”是真实问题；但错字、断笔和重叠仍在，因此 SSIM/LPIPS/Ink-IoU 仍低于 pair110+VAE9k。</li>
    <li><b>VAE9k 是解码器级修正，不是万能补丁。</b> 它能降低 Frag、改善部分墨量，但无法挽救 clean57k/PatchGAN 的错误权重；pair110+VAE9k 的收益来自“好权重 + 更稳的解码器”组合。</li>
  </ol>
</section>

<section class='page'>
  <h1>8. 重点候选视觉对照</h1>
  <h2>8.1 Heldout supported</h2>
  <div class='figure'><img src='{(FIG/'poster_heldout_top.png').as_uri()}'/><div class='caption'>固定 heldout 样本与固定噪声。pair110+VAE9k 与 pixel partial 的整体结构最接近 GT；Qwen-area 的 Frag 更接近 1，但部分笔画仍偏软/偏淡。</div></div>
</section>

<section class='page'>
  <h1>8.2 Train sampler 视觉对照</h1>
  <div class='figure'><img src='{(FIG/'poster_train_top.png').as_uri()}'/><div class='caption'>训练采样面板。pair110+VAE9k 在多数样本上保持稳定；pixel partial 与 Qwen-area 的差异更多体现在局部笔画厚度和组件连接，而非整体字形。</div></div>
</section>

<section class='page'>
  <h1>9. 部署建议与验收边界</h1>
  <div class='good'><b>默认上线：pair110 + VAE9k。</b> 它是完整训练终点中唯一在 train SSIM、heldout Ink-IoU、Frag 三项同时处于第一梯队，且没有明显近空白/过墨退化的候选。</div>
  <h2>9.1 可选策略</h2>
  <ul>
    <li><b>通用默认：</b>pair110 + VAE9k。</li>
    <li><b>完整度优先：</b>Qwen-area 115k + VAE9k。Frag 1.008、SoftInk 0.872，但相似度和感知指标较低；只在明确需要减少组件碎裂时 A/B。</li>
    <li><b>实验候选：</b>pixel partial 112.5k。heldout SSIM/LPIPS 点估计略好，但必须重新完整训练并复评后才能考虑上线。</li>
    <li><b>不再部署：</b>clean57k、PatchGAN、Qwen-topology 系列；FFT 系列没有稳定收益。</li>
  </ul>
  <h2>9.2 上线前仍需补齐</h2>
  <ul>
    <li>当前 heldout 是历史复用面板，不是独立终测；正式上线前应在一个从未参与选择的真实请求集上做盲评。</li>
    <li>缺少王羲之/行的 heldout 样本，也未训练草书槽只能做 OOD 风险监控。</li>
    <li>没有线上请求分布日志；本报告的“生产分布”是训练采样器分布，不等于真实线上流量。</li>
    <li>建议监控 near-blank、SoftInk、Frag、Ink-IoU 与分槽指标；Frag 不能单独作为越低越好的 gate。</li>
  </ul>
  <h2>9.3 最终判断</h2>
  <p><b>不是“后训练都没用”，而是多数后训练臂没有同时满足数据可靠、目标正确、更新范围受控和评测可信四个条件。</b> pair110 本身是有效基线；VAE9k 在其上提供了稳定的小幅部署收益。继续扩大 Qwen 整字重绘目标或 clean57k 坏纹理监督，只会放大失败模式。</p>
</section>

<section class='page'>
  <h1>10. 复现资产</h1>
  <ul>
    <li><code>docs/handover/assets/final_ckpt_eval/checkpoints_manifest.json</code>：23 个候选的路径、step、SHA、VAE 身份。</li>
    <li><code>docs/handover/assets/final_ckpt_eval/panels_manifest.json</code>：训练采样与 heldout 面板的构建合同、SHA 与权重。</li>
    <li><code>docs/handover/assets/final_ckpt_eval/metrics_summary.csv/json</code>：全量指标、分槽指标与配对 bootstrap。</li>
    <li><code>docs/handover/assets/final_ckpt_eval/figures/</code>：排行榜图、热图、Poster 与 23 个 checkpoint 的独立视觉页。</li>
    <li>远端完整逐样本 CSV、PNG、噪声 seed 与协议：<code>4090:/root/Workspace/DiT/assets/flux-full/final_random_eval_20261206/</code>。</li>
    <li>脚本：<code>build_final_random_eval_panels.py</code>、<code>build_final_ckpt_manifest.py</code>、<code>make_final_eval_plan.py</code>、<code>queue_final_random_eval.sh</code>、<code>summarize_final_random_eval.py</code>。</li>
  </ul>
  <p class='small'>本报告所有数值来自已完成评测的 <code>complete.json</code> 与逐样本 CSV；checkpoint 仅使用原子发布标记校验，不重新传输 GB 级权重。</p>
</section>

{candidate_sections}
</body></html>"""


def main():
    html_text = build_html()
    OUT_HTML.write_text(html_text, encoding="utf-8")
    print(OUT_HTML)
    print(OUT_HTML.stat().st_size)


if __name__ == "__main__":
    main()
