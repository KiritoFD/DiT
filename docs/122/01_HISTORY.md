# 研究历史：规范叙述与原始台账入口

稳定的主题级结论见[研究演进](../method/research/history.md)，结果与数据边界见[实验结果](../method/research/results.md)、[评测协议](../method/research/evaluation.md)和[数据谱系](../method/data.md)。本页保留独有的历史限定和能回到原始账本的入口。

## 历史修正与边界

- 2026-08已并行存在pixel/latent DDPM及latent Flow Matching；“9月首次由DDPM改为FM”不准确。早期汇总所称“数据+0.087、架构+0.013”只适用于绑定的run实例、配方和`eval_strict_midclean`重评，不能作为一般效应。
- v10b实际封存实例终点为390k；旧总览410k与之冲突。计划步数、模型条件可用和原生高分都不能替代身份及开集表现核验。
- SkelNet、条件池化、多通道和结构损失留下有价值的失败/修正记录；曾有stage1条件置零及真值骨架混入预测等问题，不能将旧分数直接解释为部署能力。
- v68/v70/v72涉及训练长度、数据和VAE等多项变化：v70在5k高于v68约.01164、65k则低约.02977；v72@50k比v68同步数高约.02984，但不是VAE单因素对照。
- Top10 S/J是双机同合同矩阵，S4结构/Ink-IoU点值较好、S0像素/感知点值较好；S4不是全面胜者。迁移、别名和J系列须按真实身份解释。
- Top8 binary、V5、pure-clean、full-clean与后训练属于不同数据和权重身份。实验计划、启动、smoke及旧现场状态都不能代替完成/评测证据。

## 原始证据

- [全周期实验编年史](../04_experiments/00_exhaustive_experiment_chronicle.md)、[499条早期run记录](../1029/full_report/early_runs.md)、[870个曲线点](../1029/full_report/early_curves.md)。499行包含失败启动、smoke/profile和无评测项，不是499项完成实验。
- [S/J同代报告](../1028/CONCLUSION_AND_NEXT_PHASE_20261028.md)、[S指标](../1028/metrics/S_full.md)、[J指标](../1028/metrics/J_full.md)、[逐臂/机器索引](../1029/full_report/README.md)。S0/S1/S4/S6/S8/S9在4090；S2/S3/S5/S7/S11及J0–J7在48机器。
- [Top8数据方法](../method/data.md)、[binary S4评测结果](../method/research/results.md)、[V5记录](../1128/README.md)、[Data.md](../../Data.md)：Top8各版数据与训练合同。
- [迁移与Decoder审计](../1031/03_TRAINING_TRANSFER_AND_DECODER.md)、[K/S4/S5身份考古](../1130clean/01_K_S4_S5_recipe_archaeology.md)：真实身份、别名与权重继承边界。

跨阶段分数不可拼成绝对排行榜；缺少身份、checkpoint或原始评测时保留UNKNOWN。
