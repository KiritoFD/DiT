# 方法证据索引

本目录索引可追溯的输入、实现和运行身份，不替代原始配置、指标、checkpoint或评测代码。规范结论先读[方法库](../README.md)与[统一实验账本](../experiments.md)。

| 证据问题 | 入口 |
|---|---|
| 实验行数、身份关联、状态和构建限制 | [台账审计](ledger_audit.md) |
| 数据版本、标签、质量与评测实现 | [数据/评测审计](data_evaluation_audit.md)、[数据方法](../data.md) |
| S/J、DiT/U-Net和历史结论冲突 | [架构审计](architecture_audit.md)、[模型页](../models/dit.md)、[U-Net](../models/unet.md) |
| 训练迁移、恢复、硬件与吞吐边界 | [工程审计](transfer_engineering_audit.md)、[容量/计算](../models/capacity_and_compute.md) |
| 后续追加的数据/模型核对 | [补充审计](data_models_followup.md) |
| 远端小型metadata来源与SHA | [`data_raw/capture_manifest.json`](data_raw/capture_manifest.json) |
| 后训练身份/指标快照 | [`latest_posttrain_20261206.json`](latest_posttrain_20261206.json) |
| 可视化来源与面板边界 | [图录](../figures/README.md) |

机器可读账本由[`scripts/build_ledger.py`](scripts/build_ledger.py)构建；图录的来源/像素检查见[`figures/catalog.json`](../figures/catalog.json)。索引脚本只写文档CSV，不更改训练、数据或模型资产。
