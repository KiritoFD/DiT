# 实验记录

本目录保留按实验阶段编写的历史报告和原始表格。研究结论与跨实验身份关系以[方法知识库](../method/README.md)及其[统一实验账本](../method/experiments.md)为入口；单篇报告里的运行状态只代表文档记录的时间点。

## 机器可读台账

| 文件 | 内容 | 边界 |
|---|---|---|
| [all_runs_20261005.csv](all_runs_20261005.csv) | 499条历史run登记及配置/评测摘要 | 登记行不等于独立训练次数；需按run identity核对。 |
| [all_runs_curves_20261005.csv](all_runs_curves_20261005.csv) | 870个历史曲线点 | 不是870次训练，也不覆盖全部后续实验。 |
| [主线对照表](mainline_20261009.csv) | 17行、187样本历史评测对照 | 仅同一评测协议内可比较；不是当前模型排行榜。 |
| [规范run身份表](../method/experiment_ledger.csv) | 跨阶段实验身份、状态与配置关系 | 包含未知或未完成状态。 |
| [评测观察](../method/evaluation_observations.csv) | 按协议记录的指标观察 | 不能忽略数据、模型、采样和指标实现差异。 |

## 研究阶段入口

- [早期实验报告](.)：单次架构、VAE、采样器和训练计划记录。
- [2026-10-28 S/J结果](../1028/README.md)：结构条件与Decoder阶段结果；各arm的指标是各自协议下的观察。
- [2026-11 Top8阶段](../1128/README.md)：3090训练与4090数据处理的历史快照，不表示当前任务仍在运行。
- [2026-12后训练](../125/README.md)：后训练分支、检查点筛查和失败/未启动边界。
- [早期实验编年史](../04_experiments/00_exhaustive_experiment_chronicle.md)：较早实验脉络与证据入口。

## 解释边界

`eval_protocol`、样本集合、VAE、灰度极性、latent缩放、采样器、seed和checkpoint身份共同决定指标含义。缺失值不应插补为实测值，smoke/中断run不应当作完成训练。跨协议横向比较前，先读[评测方法](../method/research/evaluation.md)和具体原始报告。
