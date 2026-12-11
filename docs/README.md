# 文档入口

本目录保留两类材料：按主题归纳的研究结论，以及能追溯到原始配置、指标和样本的实验记录。旧报告中的运行状态只对其记录时间有效；当前服务与资产状态看部署和维护文档。

## 当前权威入口

| 主题 | 入口 |
|---|---|
| 方法、数据、模型、训练目标与结论边界 | [方法知识库](method/README.md) |
| 实验身份、结果观察和来源追踪 | [实验账本](method/experiments.md)、[run身份](method/experiment_ledger.csv)、[来源关系](method/source_links.csv)、[评测观察](method/evaluation_observations.csv) |
| 线上模型、API、硬件与恢复 | [部署手册](deployment/README.md) |
| 4090清理清单和磁盘释放记录 | [维护入口](maintenance/README.md) |
| 历史文件和展示素材索引 | [归档索引](archive/README.md) |
| 当前收尾计划与进度 | [计划](transition_3090/plan.md)、[进度](transition_3090/progress.md) |

## 按问题查找

- 研究目标、模型路线及关键结论：[方法总览](method/README.md)、[综合结果](method/research/results.md)、[研究历史](method/research/history.md)。
- 数据来源、质量、覆盖和清洗边界：[数据方法](method/data.md)。
- DiT、U-Net、VAE、条件注入与容量：[模型方法](method/models/dit.md)、[U-Net](method/models/unet.md)、[VAE](method/models/vae.md)、[条件系统](method/models/conditioning.md)、[容量与计算](method/models/capacity_and_compute.md)。
- 预训练、训练过程和目标函数：[预训练迁移](method/training/pretrain.md)、[训练策略](method/training/training.md)、[目标函数](method/research/objectives.md)。
- 评测定义与适用范围：[评测方法](method/research/evaluation.md)。跨不同数据、VAE、采样或指标版本的数值不可直接当作同一排行榜。
- 原始历史专题：[2026-10 S/J](1028/README.md)、[2026-11 Top8](1128/README.md)、[2026-12后训练](125/README.md)。这些页面是历史报告入口，不覆盖规范账本或当前部署事实。
- 数据审计原始报告：[数据专项](data/README.md)；其中自动筛查和人工抽审不能混称为全量专家验收。
- 模型/数据历史核验：[107实验规约](107/README.md)、[108双机资产快照](108/README.md)、[105架构假设](105/README.md)。这些是带日期的旧分析，应先对照其证据范围和当前规范方法。

## 阅读约定

实验身份表包含已完成、失败、中断和待核实项目；行数不等于独立训练次数。结论需绑定 checkpoint、配置、数据、seed、采样器与评测协议。`UNKNOWN`表示目前证据不足，历史运行日志或计划表不能单独证明当前执行状态。

更完整的实验资料位于[实验目录](experiments/README.md)，实现历史见[系统文档](system/00_README.md)。旧工具索引见[脚本地图](system/README.md)；请按当前源码核对脚本是否仍存在或适用。
