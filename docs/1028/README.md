# 2026-10-28 S/J架构与Decoder实验

本目录保存Top10条件生成器的S系列条件注入矩阵、J系列Decoder目标实验、逐样本指标、原始结果与海报。这里的矩阵是单次历史实验快照，不是当前模型排行榜；具体模型身份和统计边界见规范实验账本。

## 核心结果索引

| 材料 | 用途 |
|---|---|
| [S指标汇总](metrics/S.md)、[机器数据](metrics/S.json) | 50k、val100结构/条件矩阵结果。S4在部分结构指标上点估计较高，不能据此称全指标胜出。 |
| [J指标汇总](metrics/J.md)、[机器数据](metrics/J.json) | heldout187上的Decoder/FM目标比较；J2/J3图像指标改善不代表拓扑或书风提升。 |
| [原始结果](raw/)与[清单](manifest.json) | 样本级输出、实验身份和来源核对。 |
| [S海报](posters/S_comparison.png)、[J海报](posters/J_comparison.png) | 对照样本可视化；列身份依赖同目录选择索引。 |
| [实验结论与后续问题](CONCLUSION_AND_NEXT_PHASE_20261028.md) | 当时的设计和判读边界。 |

这些比较存在单seed、小样本和各自评测合同的限制。指标摘要里的点估计不能脱离配对置信区间与具体样本解释；评测流程与限制见[评测方法](../method/research/evaluation.md)。

训练现场、当时计划及ETA已过期。后续实验身份以[规范账本](../method/experiments.md)为准，当前系统结论见[方法库](../method/README.md)。
