# 书法生成数据清洗审计

本目录保留2026年12月在3090开展的数据来源审计、质量筛查、人工抽审、恢复实验和v2清洗交付。它同时包含已完成的自动流程和仍待逐图确认的候选结果，不能把自动分级解释成专家全量验收。

## 规范入口

当前数据统计、覆盖、标签与清洗结论见[方法库数据页](../method/data.md)。v2交付快照见[最终交付报告](09_V2_FINAL_DELIVERY.md)，审计流程与逐阶段证据见下表。

| 文件 | 内容与边界 |
|---|---|
| [00_ENV_AND_PLAN.md](00_ENV_AND_PLAN.md) | 2026-12-05环境与流程计划，仅为当日快照。 |
| [01_P0_PROVENANCE_AUDIT.md](01_P0_PROVENANCE_AUDIT.md) | 来源链恢复；作品级来源仍有缺项。 |
| [02_P1_AUTO_SCREENING.md](02_P1_AUTO_SCREENING.md) | 自动图像/笔画指标，仅用于候选筛查。 |
| [03_P2_VISUAL_REVIEW.md](03_P2_VISUAL_REVIEW.md) | 可视面板与审核队列；渲染不等于完成逐图人工判定。 |
| [04_P3_P4_RESTORATION_CLEANING.md](04_P3_P4_RESTORATION_CLEANING.md) | 确定性恢复规则及算法边界。 |
| [05_P5_TIERING_DEDUP_COVERAGE.md](05_P5_TIERING_DEDUP_COVERAGE.md) | 自动分层、重复与覆盖统计；须保留规则的误差边界。 |
| [07_P7_VERIFICATION_AND_FINAL_REPORT.md](07_P7_VERIFICATION_AND_FINAL_REPORT.md) | v1候选latent的独立技术核验，不等同最终清洗验收。 |
| [08_G3_G4_VLM_V2_PIPELINE.md](08_G3_G4_VLM_V2_PIPELINE.md) | v2视觉模型筛查、恢复候选与流程记录。 |
| [09_V2_FINAL_DELIVERY.md](09_V2_FINAL_DELIVERY.md) | 48,573行Gold+Silver的v2交付及校验结果；声明仅对该快照和资产有效。 |

原始CSV、模型输出、面板和审阅记录留在原路径。候选数、机器生成的分数、有限样本人工复核及Gold/Silver标签分别代表不同证据等级；需结合具体manifest、来源身份和review状态阅读。远端文件位置见v2交付报告，路径存在本身不证明远端当前状态未变化。
