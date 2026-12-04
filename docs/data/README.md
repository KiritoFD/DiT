# 书法生成数据专项清洗文档（`docs/data/`）

本目录记录在 **3090 主机**上执行的书法生成数据专项清洗任务（P0–P7）的完整方案、阶段报告、统计结果、可视化抽查记录与决策边界。

> **红线约束**：
> - 全程仅在 **3090**（`10.176.54.42:10321`）与本地仓库执行，**严禁触碰 4090**（4090 正在运行 `posttrain_1205` 四臂 10k 串行队列）。
> - **不覆盖任何原始图、现役 `assets/flux-full/` 清单或 latent**；所有新产物写入 3090 `/root/Workspace/DiT/data_audit/`。
> - 宁缺毋滥：宁可减少低质量重复样本，也不让模型反复学习错误笔画；保留自然飞白、枯笔、合法连笔与异体。

## 目录索引

| 文档 | 阶段 | 内容 | 状态 |
|---|---|---|---|
| [00_ENV_AND_PLAN.md](00_ENV_AND_PLAN.md) | 准备 | 3090 环境核查、目录规划与 P0–P7 执行路线 | 已完成 |
| `01_P0_PROVENANCE_AUDIT.md` | P0 | 全量 124,486 行来源链恢复与 `master.csv` 审计 | 进行中 |
| `02_P1_AUTO_SCREENING.md` | P1 | 全量 124k 传统图像处理与笔画几何自动化筛查 | 待开始 |
| `03_P2_VISUAL_REVIEW.md` | P2 | 分层抽查与高风险候选实际看图复核 | 待开始 |
| `04_P3_P4_RESTORATION_CLEANING.md` | P3–P4 | 原图恢复、确定性传统清洗与修复前后对照 | 待开始 |
| `05_P5_TIERING_DEDUP_COVERAGE.md` | P5 | Gold/Silver/Bronze/Reject 四级划分、去重与覆盖分析 | 待开始 |
| `06_P6_STROKE_AND_DEFECT_BANK.md` | P6 | 多尺度 `StrokeBank` 与 `DefectBank` 构建 | 待开始 |
| `07_P7_VERIFICATION_AND_FINAL_REPORT.md` | P7 | 独立验收、S4 VAE 重新编码与最终质量报告 | 待开始 |
