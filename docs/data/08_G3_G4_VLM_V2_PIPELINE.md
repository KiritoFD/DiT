# G3–G4 v2：Qwen3-VL 视觉裁判、GPU 特征蒸馏与确定性恢复

> 执行位置：仅 3090 `/root/Workspace/DiT/data_audit/`；未访问或修改 4090。
> 代码：`tools/data_audit/v2/` 与已有 `tools/data_audit/g{1a,1b,2a,2b,3a,4a}_*.py`。
> 新产物全部写入 `data_audit/deep_clean_v2/`，不覆盖 `assets/flux-full/`、v1 `cleaned_images/` 或 `latents/v1/`。

## 路线修正

草书 OCR 在 3090 上已被实证不适合作为质量门槛：`怀素_草` 的 Duguang top-1 仅 43.94%。因此 v2 不再以 OCR 作为主要裁判，而是组合：

1. **全量非 OCR 视觉/生成信号**：P1/P5 形态学、Duguang 192-d 视觉 embedding、VGG16 LPIPS、S4@100k FM loss 与书风 affinity。
2. **Qwen3-VL-8B 直接视觉复核**：比较 raw 与当前 final，判断失真、边框/邻字、视觉缺陷、raw 可用性和 1–5 美学等级；不做 OCR。
3. **Restoration v2 候选**：从 raw 重新生成保守灰度候选，供 VLM 与现役 final 三方比较。
4. **分组 5-fold surrogate**：仅在 VLM 已标记队列上训练，以 `source_group_id` 分组避免同源泄漏，再蒸馏到全量 124,486 行。

## 已完成的全量 GPU 审计

| 阶段 | 产物 | 实测 |
|---|---|---|
| G1a | `g1a_duguang_audit.npz` | 124,486 行，76.33s；保留视觉 embedding，OCR 仅作非草书辅助 |
| G2a | `g2a_lpips_audit.npz` | 124,486 对，784.89s，约 158.7 img/s；raw–Klein LPIPS p50=0.4863 |
| G2b | `g2b_s4_audit.npz` | 124,486 行，878.5s，约 141.8 img/s；FM detrended z>2.5 为 2,647 行 |
| G3a | `g3a_cohort_masks.npz` | 选出 19,611 行（15.75%）进入直接 VLM 审计 |

G1b PP-OCRv5 在 40,192/124,486 后中断，未生成完整结果；它不是 v2 的关键路径，也不用于草书或美学裁决。

## Qwen3-VL 校准与全量队列

模型：`/root/Workspace/models/Qwen3-VL-8B-Instruct`，BF16 + SDPA，单卡 3090。

- 690 个 `unrecoverable_klein_corrupt` 校准集已跑完：98.26s，7.02 img/s。
- 输出轴为 `D_logodds, B_logodds, P_logodds, U_logodds, Q_grade`。
- 校准集 `Q_grade` p50=4.126，表明原始 log-odds 判定比直接生成文本更稳定；但校准集是高风险非随机样本，不能外推为全量缺陷率。
- 与 690 行首轮人工建议对齐后，`D_logodds` 区分 `restore_original` 的 ROC AUC=0.854；恢复组均值 1.391，`keep_final`/`keep_klein` 分别为 -0.193/-0.459。这支持 VLM 失真轴作为恢复排序信号，但不把单轮人工意见当作最终签核。
- 19,611 行直接 VLM 队列已启动，输出 `g3_vlm_pair_full.npz`；完成前不把校准分数当作最终标签。

## Restoration v2

`g4a_restore_v2.py` 对同一 19,611 行执行 raw → 256×256 保守灰度恢复：

- 红印掩码更严格，避免把泛黄纸误当印章。
- 边框 median 判断极性。
- 距离变换门控除尘，保留飞白、枯笔与近笔尖点。
- 墨量下限改为 0.003，避免误杀“一/二/乙”等极简字。
- 实测 19,609 成功、2 失败（`qc_fail` 1、`raw_no_contrast` 1），耗时 22.83s。
- 候选目录：`deep_clean_v2/restored_v2_candidates/`；失败样本不自动补笔或强制通过。

## Surrogate 与验收门

`g3c_vlm_surrogate.py` 使用 P1/P5 + 视觉 embedding + LPIPS + S4 特征，按 `source_group_id` 分组 5-fold CV，输出全量五轴预测与 OOF 指标。只有满足以下条件才进入最终分级：

1. VLM 队列完整结束，NPZ 行数、ID、轴名与 19,611 行清单精确一致。
2. Surrogate OOF 各轴 Pearson/Spearman 与 defect AUC 被记录；低相关轴不单独用于 Reject。
3. Restoration 候选与 final 的高风险样本完成 Qwen3-VL trio 比较；`both unusable` 不进入训练。
4. Gold 只从直接 VLM 高等级且无风险标记的样本产生，禁止为凑 3,000–10,000 目标降标。
5. v1 Bronze 只有在 trio 明确选择 Restoration v2、赢家等级≥4.0、来源已知且无 eval/人工来源 hold 时才可恢复为 Silver；其余 Bronze 不自动放行。
5. `cell_dup97` 仅生成近重复审阅候选；P0 精确像素重复为 0，没有来源/扫描身份证据时不自动排除同格合法异体。
5. 最终 manifest、图像路径、latent 身份与来源组切分全部校验通过后，才编码 `latents/v2/`。

## V2 交付脚本

- `g3c_vlm_surrogate.py`：分组 5-fold CV，输出全量五轴预测与 OOF 指标。
- `run_after_pair.sh`：等待并校验 pair 产物后，在 `pipeline.lock` 下串行执行 trio 与 surrogate，防止重复 GPU 任务。
- `g5_build_v2_manifests.py`：生成 Gold/Silver/Bronze/Reject、master_v2 与 clean 清单，并把 clean 图像 hardlink 到 `cleaned_images_v2/`。
- `g6_build_banks.py`：从 Gold 提取 8/16/32/64 StrokeBank，从 trio 判定构建成对或非成对 DefectBank。
- `g7_latents_v2.py`：冻结 clean manifest，仅对 Restoration v2 或 v1 已改图重编码，其余按 img_id 复用原 latent。
- `g8_final_audit.py`：独立检查清单、图像身份、银行资产、latent 覆盖与有限性，生成 `FINAL_REPORT.md`。

最终状态：G1a/G2a/G2b/G3a/G3 pair/G3 trio/G3c/G4a/G5/G6/G7/G8 均已完成。Clean 48,573 行（Gold 1,199、Silver 47,374），StrokeBank 13,983 patches、DefectBank 16,431 行、latent v2 12 shards；独立验收通过。详见 [09_V2_FINAL_DELIVERY.md](09_V2_FINAL_DELIVERY.md)。
