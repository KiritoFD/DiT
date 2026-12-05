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
| [01_P0_PROVENANCE_AUDIT.md](01_P0_PROVENANCE_AUDIT.md) | P0 | 全量来源链恢复与作品身份边界 | 已完成（作品级来源仍有缺口） |
| [02_P1_AUTO_SCREENING.md](02_P1_AUTO_SCREENING.md) | P1 | 全量传统图像与笔画指标筛查 | 已完成（候选标记，不是缺陷确诊） |
| [03_P2_VISUAL_REVIEW.md](03_P2_VISUAL_REVIEW.md) | P2 | 实际渲染面板与待审逐图队列 | 部分完成；438 张渲染，无逐图人工标签 |
| [04_P3_P4_RESTORATION_CLEANING.md](04_P3_P4_RESTORATION_CLEANING.md) | P3–P4 | 原图确定性恢复与生成修复边界 | 已运行；需保留算法判定边界 |
| [05_P5_TIERING_DEDUP_COVERAGE.md](05_P5_TIERING_DEDUP_COVERAGE.md) | P5 | Gold/Silver/Bronze/Reject 分级、精确重复与覆盖 | 自动初筛完成，待人工复核 |
| [06_P6_STROKE_AND_DEFECT_BANK.md](06_P6_STROKE_AND_DEFECT_BANK.md) | P6 | 多尺度 StrokeBank 与 DefectBank | 待人工确认 Gold 来源 |
| [07_P7_VERIFICATION_AND_FINAL_REPORT.md](07_P7_VERIFICATION_AND_FINAL_REPORT.md) | P7 | 独立验收与 S4 VAE latent 导出 | 候选 latent 已导出；最终数据质检未完成 |
| [08_G3_G4_VLM_V2_PIPELINE.md](08_G3_G4_VLM_V2_PIPELINE.md) | G3–G4 v2 | Qwen3-VL 视觉裁判、GPU 特征蒸馏与确定性恢复 | 已完成 |
| [09_V2_FINAL_DELIVERY.md](09_V2_FINAL_DELIVERY.md) | v2 交付 | 最终分级、银行资产、latent 与独立验收 | 已完成：Clean 48,573 行 |

## 当前状态与人工验收门

P0–P5 已生成来源清单、自动筛查、raw 恢复结果和自动分级；全量人工验收尚未完成。P3 的 690 个 `unrecoverable_klein_corrupt` 逐图首轮已完成并按 ID 对齐：680 个首轮意见，另 10 个样本经二次复核。行级建议汇总在 `unrecoverable_klein_corrupt_final_round1.csv`；不是最终处置签核。2,774 个 `restore_rejected_qc` 和 4 个 `restore_failed_keep_orig` 仍待逐图审阅。`tools/data_audit/prepare_manual_review.py` 已生成 raw/preprocess/Klein/final/STD 五图面板及审阅表。

P5 自动候选目前为 72,383 Silver、51,413 Bronze、690 Reject、Gold=0；Silver/Bronze 仍待人工验收。P7 的 72,349 行候选 latent 暂存在 3090：原 66,887 条按身份复用，5,462 张恢复图重新编码。64 行 CUDA 复编码身份/解码抽检通过，但这不是数据质量通过证明，不能当作正式 clean 资产。审阅已建议 153 张从 raw 恢复；这些图尚未逐条执行恢复，改图后须重建对应 latent。

P5 特征计算由 3090 CUDA 批量处理最终图的墨量、边缘梯度、边界和 bbox；CPU 并发用于图像加载、连通域/孔洞特征、文件身份与清单操作。P7 使用 3090 CUDA VAE 批量重编码恢复图。

v2 已改为视觉/美学优先：G1a 全量视觉 embedding、G2a 全量 LPIPS、G2b 全量 S4 FM/writer affinity 均完成；Qwen3-VL-8B 已直接判定 19,611 行，Restoration v2 对同队列生成 19,609/19,611 个 raw 恢复候选，并由 trio 选定最终图像。详细方法与验收门见 [08_G3_G4_VLM_V2_PIPELINE.md](08_G3_G4_VLM_V2_PIPELINE.md)。

v2 最终交付已完成：Gold 1,199、Silver 47,374、Clean 48,573；StrokeBank 13,983 patches、DefectBank 16,431 行、latent 12 shards。独立验收通过，详见 [09_V2_FINAL_DELIVERY.md](09_V2_FINAL_DELIVERY.md)。

## 质量声明边界

历史 P2 面板只实际渲染 438 个样本；此前报告提到的 2,180 是按槽随机抽样的数量，没有保存逐 ID 清单或审核标签。`p2_build_review_panels.py` 现会生成可填写的 `p2_stratified_review_manifest.csv`，其中尚未填写人工结论的行明确标为 `not_reviewed`。历史精确率估计及“690 张均经人工逐张确认”等说法均撤回。

3090 的旧 11,214 张 `flux` 来源样本缺少作品 ID。它们在 Bronze 隔离，作品级 train/eval 泄漏状态仍为未知；不得把来源数据集或 `pair_id` 当作作品身份。Gold 暂为空集，候选 Silver 只表示通过当前保守自动规则，不表示书法家/字形专家已确认艺术质量。P7 额外隔离了 34 个 eval200 感知近似候选，远端数据保存在 `data_audit/latents/v1/`。
