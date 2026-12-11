# S4 部署与评测交接包（2026-12-07）

## 报告

- [部署交付报告 PDF](DEPLOYMENT_HANDOVER_20261207.pdf)：37 页，包含上线候选与 A/B 设计、逐书家书体对照、真实样例、实验历史、统计结果、checkpoint 身份及中间/淘汰配置附录。
- [Checkpoint 评估 PDF](FINAL_CHECKPOINT_EVALUATION_20261207.pdf)：22 页，包含候选模型比较、Seen/Heldout 面板、分槽结果和失败分析。
- [LaTeX 主源](DEPLOYMENT_HANDOVER_20261207.tex)及[排版片段](source/)用于重建部署报告。原始QA记录仍对应2026-12-07早期编译版；当前仓库PDF的页数和页码摘要以随包PDF为准。历史QA不代表现文件版本。

## 主要结果与边界

交付评测包含26种模型/VAE配置（20个生成器权重和6个VAE9k组合）、60组评测与19,144个输出。固定评测身份和图片来源见[provenance](assets/deployment/provenance.json)、[legacy96指标及身份](assets/legacy96_same_grade/)和[原checkpoint评估资产](assets/final_ckpt_eval/)；[冻结spec](evaluation/spec.json)及[实际队列记录](assets/legacy96_same_grade/queue.log)保留评测合同。

| 配置 | 交接结论 |
| --- | --- |
| full-clean100k + stock VAE | 交接报告中的通用体验候选；笔画层次、字内空间与原生墨色表现较稳。细笔和草书仍有缺陷。 |
| 96 binary30k + stock VAE | 交接报告中的审美备选；夕、來的部分笔势较简洁。96王行未训练，不能作为宋楷首选；历史反例和有限样本排序均保留。 |
| pair110 + VAE9k | 首轮A/B候选。heldout SSIM .5246、Ink-IoU .3076、Frag 1.1606；与原VAE相比LPIPS及严格骨架有配对区间支持的伤害，未获正式接受。 |
| 原VAE pair110 | 完整生成器开发基线及恢复对照。 |
| pixel partial 112.5k | 有效研究快照；后续训练在113,890停止，115k未完成；差值区间不足以确认优势。 |
| Qwen-area 115k + VAE9k | 完整度比较项；全局Frag接近1，但部分槽仍有缺笔或错合风险。 |
| FFT115k + VAE9k | 宋徽宗/米芾专项比较，不代表通用升级。 |
| clean57k、PatchGAN、raw Qwen-topology | 当前不推荐部署；负结果和可复核证据保留。 |

报告中的“推荐”描述2026-12-07候选评测与定性比较，不代表已部署或科学验收。评测缺少第二训练seed、独立作品和线上延迟证据；heldout曾用于选参，且pair110+VAE9k没有OOD评测。旧96模型在共同面板上的seen/OOD标签不能替代其自身训练槽定义。VAE9k发布记录验证到9,150步，10k完成状态未核实。当前线上模型身份见[部署模型表](../deployment/models.md)，[服务合同](../deployment/service.md)及[恢复命令](../deployment/recovery.md)以部署目录为准。

## 复现与证据

从仓库根目录可运行报告数据构建与QA脚本：

```powershell
python docs/handover/build/deployment_assets.py
python docs/handover/build/deployment_report.py
python docs/handover/build/deployment_qa.py
```

构建依赖Pillow、NumPy、Matplotlib、PyMuPDF、XeLaTeX、latexmk及Poppler。QA脚本可重建逐页渲染和自动检查；人工审图需重新执行。它不会重跑GPU评测，也不会hash图片、latent或大权重。旧Windows CPU预检失败spec留在[evaluation/failed_preflight](evaluation/failed_preflight/)；GPU启动前已修正路径。旧权重转存记录为三份合计5,553,900,251字节，原权重保留。

[旧版checkpoint评估PDF](FINAL_CHECKPOINT_EVALUATION_20261207.pdf)为本包独立报告。旧部署PDF迭代版已删除，源文件和图片可按需重建；不将已删除版本的页数当成当前版本页码。
