# 历史覆盖与原始证据索引

本页仅提供复核入口。实验结论按主题汇总于[研究方法文档](../method/README.md)；逐run、逐端点、曲线和机器归属仍以引用的原始台账为准。早期冻结表含499条目录/run记录、158种`experiment_name`；它们包含失败启动、smoke/profile和无评测记录，不等于499项完成实验。

| 主题 | 规范摘要 | 原始记录 |
|---|---|---|
| 2026-08至10 DiT、STD、v系列与预训练 | [研究演进](../method/research/history.md) | [全周期编年史](../04_experiments/00_exhaustive_experiment_chronicle.md)、[499行run表](../1029/full_report/early_runs.md)、[870点曲线](../1029/full_report/early_curves.md) |
| Top10 S/J矩阵与Writer/Decoder | [历史](../method/research/history.md)、[结果](../method/research/results.md) | [1028主报告](../1028/CONCLUSION_AND_NEXT_PHASE_20261028.md)、[S指标](../1028/metrics/S_full.md)、[J指标](../1028/metrics/J_full.md)、[逐臂/机器索引](../1029/full_report/README.md) |
| P125/P75、A/B/C、K和迁移 | [研究演进](../method/research/history.md) | [训练配方](../TRAINING_RECIPES_S4_S5_K.md)、[迁移报告](../1031/03_TRAINING_TRANSFER_AND_DECODER.md)、[K/S4/S5身份审计](../1130clean/01_K_S4_S5_recipe_archaeology.md) |
| Top8数据阶段和近期评测 | [数据](../method/data.md)、[评测](../method/research/evaluation.md)、[结果](../method/research/results.md) | [Top10与binary S4协议](../method/evidence/data_models_followup.md)、[Data.md](../../Data.md)、[1201原始JSON及pilot](../1201/README.md) |
| foreground、极性、数据质量 | [结果与目标](../method/research/results.md)、[数据](../method/data.md) | [本目录日期证据](README.md)、[评测合同](../../tools/posttrain_1203/report/ANALYSIS_PROTOCOL.md) |

**硬件归属边界：** Top10矩阵是双机实验：S0/S1/S4/S6/S8/S9在4090；S2/S3/S5/S7/S11及J0–J7在48机器。2026-12 foreground matched runs在3090；历史记录里的4090瞬时资源与进程状态不得当成当前服务实测。逐run归属需回到resolved config、日志和完整标记，不按目录名称推断。

对冲突优先采用具有checkpoint、CSV/manifest与评测身份的后续审计。source work未知、评测图片缺失或checkpoint状态不明时保留UNKNOWN；计划、启动、smoke、部分运行不冒充完成。
