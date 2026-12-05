# 书法生成数据 v2 最终交付

**完成时间：2026-12-05 21:40 +0800。执行位置：仅 3090；未访问或修改 4090。**

## 最终规模

| 等级 | 行数 | 用途 |
|---|---:|---|
| Gold | 1,199 | 高质量后训练、StrokeBank |
| Silver | 47,374 | 主模型训练 |
| Bronze | 75,912 | 隔离，不进入 clean |
| Reject | 1 | 不参与训练 |
| **Clean** | **48,573** | Gold + Silver |

Gold 实际为 1,199，未达到 3,000–10,000 的建议区间下限；这是严格门槛下的真实结果，没有为凑数降低标准。

- 全量：4,067 个字符、15,499 个书家×书体×字符格、5,179 个单例格。
- Clean：9,223 个字符格、3,402 个单例格。
- 11,214 行旧 flux 样本因作品 ID 缺失继续留在 Bronze。
- 737 行 eval200 同字感知近似候选 holdout。
- 29,792 行近重复候选仅登记，不自动排除，避免误杀同格合法异体。

## GPU 质检结果

- Qwen3-VL-8B pair：19,611 行，2,809.95s，6.98 img/s。
- Qwen3-VL-8B trio：19,609 行，2,862.24s，6.85 img/s。
- Trio 选择：Restoration v2 9,948、现役 final 6,482、同等 3,178、两者不可用 1。
- 分组 5-fold surrogate OOF：
  - D/B/P defect AUC：0.891 / 0.907 / 0.874。
  - Q≥4 AUC：0.828。
  - Q Pearson 0.610、Spearman 0.738。
- 690 行校准集上，D 轴对人工 `restore_original` 建议 AUC=0.854。

## 交付资产

3090 `/root/Workspace/DiT/data_audit/` 下：

| 资产 | 路径 | 内容 |
|---|---|---|
| 全量审计产物 | `deep_clean_v2/` | G1a/G2a/G2b/G3 pair/trio/surrogate、Restoration v2、日志 |
| 分级清单 | `manifests_v2/` | `gold.csv`、`silver.csv`、`bronze.csv`、`reject.csv`、`clean.csv`、`master_v2.csv` |
| 版本化 clean 图像 | `cleaned_images_v2/` | 48,573 张 256×256 图像，与选定源文件 hardlink |
| StrokeBank | `stroke_bank/` | 13,983 patches；8/16/32/64 四尺度 |
| DefectBank | `defect_bank/` | 16,431 行，16,430 组成对样本 |
| Latent | `latents/v2/` | 12 shards / 48,573 行；10,680 重编码、37,893 复用 |
| 最终报告 | `FINAL_REPORT.md`、`final_audit.json` | 独立验收结果 |

## 验证

- 48,573 行 clean 图像逐行通过 256×256、路径与 hardlink 身份检查。
- Gold 全部来自直接 Qwen3-VL，等级≥4.0，且通过来源、风险、eval、近重复与书风门槛。
- Latent 保持 S4 VAE 合同：SF=`0.17382337054525954`，SHIFT=`1.227033472576295`。
- 64 行与导出同批次 GPU 重编码在 `atol=rtol=1e-3` 内通过；解码 `[64,3,256,256]` 全有限。
- 原图、现役 `assets/flux-full/`、v1 `cleaned_images/` 与 `latents/v1/` 未覆盖。

## 复现入口

```bash
PY=/root/miniconda3/envs/s4_cpu_eval/bin/python
cd /root/Workspace/DiT
$PY data_audit/scripts/v2/g5_build_v2_manifests.py \
  --pair-npz data_audit/deep_clean_v2/g3_vlm_pair_full.npz \
  --surrogate-npz data_audit/deep_clean_v2/g3c_surrogate.npz \
  --trio-npz data_audit/deep_clean_v2/g3_vlm_trio_full.npz \
  --gold-grade 4.0 --silver-grade 3.5
$PY data_audit/scripts/v2/g6_build_banks.py
flock -n assets/flux-full/pipeline.lock $PY data_audit/scripts/v2/g7_latents_v2.py export
$PY data_audit/scripts/v2/g8_final_audit.py
```

## 声明边界

- OCR 不是主要裁判；草书 OCR 已知不可靠。
- surrogate 只用于保守分层和排序，不单独确认字形或艺术真实性。
- Bronze/Reject 保留在原审计空间，未物理删除。
- 本交付是视觉/来源保守筛选后的可训练资产，不声称所有样本都经过书法专家逐图签核。
