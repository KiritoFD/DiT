# 3090 环境核查与专项清洗执行规划

**日期**：2026-12-05  

**执行主机**：`3090`（SSH端口 `10321`，历史容器部署）
**隔离声明**：全程不触碰 `4090`。本文清洗产物中 P7 latent 是自动筛选候选的暂存编码，不等于完整人工验收后的最终训练资产。

## 1. 3090 硬件与环境现状

| 项目 | 实测状态 |
|---|---|
| CPU | 40 核 |
| 内存 | 251 GiB 总量 / 220 GiB 可用 |
| GPU | NVIDIA GeForce RTX 3090 24 GB（当前空闲，0% 占用） |
| 磁盘 `/root/Workspace` | 7.3 TiB 总量 / **4.7 TiB 可用**（已用 33%） |
| 图像处理 Python 环境 | `/root/miniconda3/envs/s4_cpu_eval/bin/python`（含 `numpy`, `cv2`, `scipy`, `skimage`, `PIL`, `torch`） |
| 表格/数据分析 Python 环境 | `/opt/conda/envs/gtorch/bin/python`（含 `numpy`, `cv2`, `scipy`, `PIL`, `torch`, `pandas`） |

## 2. 3090 既有数据资产盘点

- **现役训练数据（只读，不覆盖）**：`/root/Workspace/DiT/assets/flux-full/`
  - `train.csv` / `train_weighted_50k.csv`：124,486 行，9 槽位，4,067 字
  - `train256/`：124,486 张 Klein 256×256 清洗图
  - `latents/`：13 个 shard（`SF=0.17382337054525954`, `SHIFT=1.227033472576295`）
- **上游来源与历史处理资产（3090 本机可得）**：
  - `/root/Workspace/jdj/`：含 `data.xlsx`（190 MB）、`zitie_jpg/`、`zitie_png/`、`top8_images_20261127/`、`top8_binary_clean_20261127/`、`top8_binary_clean_256_crop/`、`top8_binary_clean_v4_256/`、`top8_binary_clean_v5_merged/`、`top8_clean_v5_final2_20261128/`、`flux_clean/`
  - `/root/Workspace/DiT/assets/new8_20261115/data_binary/`、`assets/top8_merged_20261127/std_bbox64/`、`assets/top8_clean_v5_final2_20261128/`

## 3. 3090 交付目录

全部新产物写入 `/root/Workspace/DiT/data_audit/`：

```text
/root/Workspace/DiT/data_audit/
├── README.md
├── manifests/          # master.csv, gold.csv, silver.csv, bronze.csv, rejected.csv
├── provenance/         # 来源链核验 JSON/CSV
├── quality_statistics/ # 全量 124k 图像与笔画几何特征 npz/csv/json
├── review_panels/      # 分书家、分缺陷类型的可视化拼图（轻量级拉回本地看图）
├── repair_logs/        # 确定性清洗与原图恢复日志
├── cleaned_images/     # 修正/恢复后的 256×256 图像（版本化，不覆盖原图）
├── latents/            # 按 S4 VAE 合同暂存编码的自动候选；人工终审后需重建最终版
├── stroke_bank/        # Gold 多尺度笔画 Patch (8/16/32/64)
├── defect_bank/        # 典型缺陷与正确对照样本库
├── scripts/            # 全部可复现脚本
└── FINAL_REPORT.md
```
