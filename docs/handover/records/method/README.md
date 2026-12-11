# 单字书法生成方法知识库

本知识库把2026-08以来分散的研究报告、运行登记、评测CSV/JSON、训练配置、数据manifest、硬件快照与结果图连接起来。结论文档说明支持范围；逐run identity在[`experiment_ledger.csv`](experiment_ledger.csv)，来源逐行映射在[`source_links.csv`](source_links.csv)，protocol-level指标值在[`evaluation_observations.csv`](evaluation_observations.csv)，原始run和指标文件仍是事实来源。

## 研究目标与当前模型I/O

输入推理时可获得的汉字几何条件（当前主线为64×64 STD/STD-soft）、目标Writer/Calligrapher与Script ID；当前Top8生成器为CNN U-Net，在4×32×32 SD-VAE latent上学习Flow-Matching velocity，Heun ODE采样后由与checkpoint同合同的VAE decoder解码到256×256灰度/墨迹书法图。早期DiT/DDPM与表格字符条件属于不同历史主线，不伪装成同一生成器换壳。复现时必须从特定run身份读取灰度极性、SF/SHIFT、posterior mode/sample、remap、采样器和图像值域。

任务目标是生成保留合法字形、局部笔势、墨色与变化的条件书法分布，不存在唯一像素模板。评估分别看内容可读、Writer/Script身份、笔画几何、图像质量、来源/字符泛化；SSIM、Ink-IoU、OCR、Writer AUC和单一总分都不能替代盲读审美评估。

## 当前合同和最重要认识

| 项目 | 当前可支持的陈述 | 边界 |
|---|---|---|
| 模型 | Top8主线使用CNN U-Net/Flow Matching、4×32×32 latent与STD-soft / Writer / Script条件；历史DiT并非同一个模型的旧名称。 | 受控DiT-vs-U-Net匹配未完成。 |
| 数据 | full-clean 124,486行、九个Writer×Script槽；15,499精确writer×script×character格，5,179格singleton。 | 作品级独立多样性远低于图像行数所能表明；v2 clean为2,563 unique训练标签。 |
| 当前开发参考 | pair110@110k在复用eval200上出现SSIM/LPIPS/Ink-IoU正向开发信号；两轮宋徽宗mix50都没有在Kai9上优于pair110的综合像素/重叠指标。 | eval200参与调参且无第二seed，pair110不是独立测试冠军。 |
| 有受控结构证据 | Top10 scratch matrix64中S4在Ink-IoU和容差Skeleton F1的点估计高，S0的SSIM/LPIPS高。 | 配对区间多跨零，单seed/100字；不要宣称全指标胜出或泛化优势。 |
| 失败经验 | target-derived前景权重、clean57k全模型微调、raw topology mix50都出现目标方向外的tradeoff；area-matched Qwen第二臂相对raw-target Kai9提升墨量、Ink-IoU并降低Frag，但仍低于pair110的Kai9 SSIM/Ink-IoU且LPIPS较差，Frag更低和墨量比更近1不等于拓扑或审美修复。 | 只限制已测数据/配方；不证明所有结构或数学loss无用。 |
| 当前瓶颈 | 低支持字格与来源质量、STD到书家书写的几何域差、latent结构与像素目标错配、缺少独立验证共同限制。 | 这些因素未由一个统一匹配设计拆成纯贡献比例。 |

## 主要研究发现

1. 8月已有latent Flow Matching实验，项目不是按旧总览中“9月才从DDPM切FM”的单一路线发展。
2. S1只把Global AdaGN换成Spatial AdaGN时，SSIM/LPIPS与风格读数退化，低Frag伴随变粗；S4加入Writer×STD局部表示后恢复折中，但S4与S0的多数paired区间跨零。
3. DiT→U-Net、72M→114M、VAE变化等路线通常同时改数据、结构、训练暴露或协议，不能将整体提升归为单一因果。
4. VAE round-trip良好不意味着生成器latent拓扑正确；K latent oracle和Decoder实测支持分段诊断生成latent与渲染器。
5. 124k图像只覆盖15.5k精确字格且含大量单例；版本/来源/作品身份和合法异体比行数更关键。full-clean的“0 blank / 56高墨旗标”不是全量质量验收。
6. 12月前景加权提高Ink-IoU但损害像素指标/增墨；clean57k与raw-Qwen专项让模型在面板上抽细或碎裂；area-match Qwen第二臂训练和评测均已完成。相raw topology arm，Kai9均值Ink-IoU `.2507→.2759`、soft-ink `.7197→.9112`、Frag `2.537→1.524`；相pair110则SSIM/Ink-IoU较低、LPIPS较高，而Frag较低、soft-ink更近1。这些方向不能单独证明拓扑/审美修复。重用面板的全局N=200和Kai9 N=9见[结果表](../../../method/research/results.md)；该训练输出poster未本地取得，不能把clean57k样图当area-match结果。
7. Matrix64 S4的可支持优势是Top10单seed/val100中的结构和墨迹折中，不证明全局winner；J2 decoder联训的SSIM/LPIPS改善不是纯Decoder净因果。
8. CUDA/CPU评测标记、99% GPU utilization和状态快照都要绑定实际run目录/checkpoint CSV；编译/读取优化的吞吐只在相同模型、设备和实现口径内解释。

## 阅读顺序

| 文档 | 职责 |
|---|---|
| [`history.md`](../../../method/research/history.md) | 按真实时间戳重建问题演化、路线改变和旧结论更正。 |
| [`experiment_ledger.csv`](experiment_ledger.csv)、[`source_links.csv`](source_links.csv)和[`evaluation_observations.csv`](evaluation_observations.csv) / [`experiments.md`](experiments.md) | 全源登记、身份粒度、实验状态和逐臂观察。 |
| [`data/README.md`](../../../method/data.md) | 来源、数据版本、覆盖、标签、清洗与质量边界。 |
| [`models/dit.md`](../../../method/models/dit.md), [`unet.md`](../../../method/models/unet.md), [`vae.md`](../../../method/models/vae.md) | 模型主干、Writer/STD条件、VAE与Decoder作用。 |
| [`models/conditioning.md`](../../../method/models/conditioning.md), [`params.md`](../../../method/models/capacity_and_compute.md) | 条件信息与使用证据、计算规模与容量归因。 |
| [`research/objectives.md`](../../../method/research/objectives.md) | DDPM/FM、结构/像素/前景/pair/偏好目标定义和失败边界。 |
| [`training/pretrain.md`](../../../method/training/pretrain.md), [`training/training.md`](../../../method/training/training.md), [`training/hardware.md`](../../../method/models/capacity_and_compute.md) | 迁移、优化超参/恢复、硬件与真实训练速度。 |
| [`research/evaluation.md`](../../../method/research/evaluation.md) | 面板、指标实现和统计推断范围。 |
| [`research/results.md`](../../../method/research/results.md), [`future_directions.md`](../../../method/research/future_directions.md) | 协议内Pareto、已验证发现、下一步优先级。 |
| [图示资产](../../../method/figures/README.md), [`evidence/`](../../../method/evidence/README.md) | 同面板样例、data/raw快照、审计文件及SHA provenance。完整宋徽宗楷9/草12对照是clean57k全模型微调，不是area-match模型输出。 |
| [全仓文档目录](../../../archive/README.md) | 文档分类与范围受控图像证据清单；原始文件留在原处。 |
| [知识库验收记录](../../../method/validation.md) | 文档目录、台账关系、相对链接、可视化SHA与可重复构建检查。 |

## 证据等级与未知值

- **A**：权重/checkpoint SHA、completion、resolved config、逐样本CSV/JSON或可直接执行的架构/评测代码。
- **B**：可定位的实验报告、Poster或有明确来源的交接快照。
- **C**：计划、README摘要、过期队列状态、口述解释。
- 状态词区分`COMPLETED`、`PARTIAL`、`FAILED`、`ABORTED`、`SMOKE_PROFILE`、`PLANNED`、`QUEUED`、`RUNNING`、`NOT_STARTED`和`SUPERSEDED`。日期旧的RUNNING快照不表示仍在运行。
- 缺数据、硬件身份、VAE或训练seed时显式写`UNKNOWN`；“报告说”不能替换原始文件核对。

原始文件从不由本方法总结覆盖。新发现的冲突应作为有链接的勘误保存，供后续按同一行/同一checkpoint追溯。
