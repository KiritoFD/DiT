# P0：全量 124,486 样本数据来源与处理链恢复审计

> 执行机器：`3090` (`1616e754d275`)｜耗时：`16.37s`｜脚本：[p0_provenance.py](file:///g:/GitHub/DiT/tools/data_audit/p0_provenance.py)
> 产物：`/root/Workspace/DiT/data_audit/manifests/master.csv`、`/root/Workspace/DiT/data_audit/provenance/p0_summary.json`

## 1. 核心结论：100% 完整处理链恢复

全量 `assets/flux-full/train.csv` 共 **124,486** 条训练样本，已全部恢复从**原始扫描图 → 二值化中间图 → Klein 前处理输入 → Klein 清洗图 → STD 字形图**的五段完整链路，零缺失：

| 链路环节 | `new` 组 (`jdj_v4_clean`, 113,272) | `flux` 组 (`mccd`/`hcsu_*`, 11,214) | 存在率 |
|---|---|---|---|
| **原始扫描图 (`raw_scan_path`)** | `/root/Workspace/jdj/zitie_jpg/zitie/.../*.jpg`（RGB/灰度高分辨扫描） | `data/selection_8writers/imgs/{img_id}.png`（256×256 灰度 256 级） | **124,486 / 124,486 (100%)** |
| **二值源图 (`binary_source_path`)** | `/root/Workspace/jdj/zitie_png/.../*.png`（mode P 二值） | `assets/new8_20261115/data_binary/.../{img_id}.png` | **124,486 / 124,486 (100%)** |
| **Klein 输入 (`processed_path`)** | `top8_binary_clean_v4_256/images/...` | `top8_binary_clean_v5_merged/images/...` | **124,486 / 124,486 (100%)** |
| **当前清洗图 (`cleaned_path`)** | `assets/flux-full/train256/...` (`klein_clean_full_20261129`) | 同左 | **124,486 / 124,486 (100%)** |
| **STD 标准字形 (`std_glyph_path`)** | `assets/top8_merged_20261127/std_bbox64/{script_id}/U+{ord:05X}.png` | 同左 | **124,486 / 124,486 (100%)** |

> [!IMPORTANT]
> 关键发现：`zitie_jpg` 与 `selection_8writers/imgs` 100% 在本机 3090 可访问，意味着 P3/P4 可以直接从**未经过激进二值化与 Klein 生成式篡改的原始灰度/彩色扫描图**恢复高质量真迹，无需在 `flux-full` 上做二次生成式清洗。

## 2. 关键风险与审计发现

1. **简繁/异体多字符映射 (`jdj_multi_char_rows`)**：在 `jdj` 原始表 `images.csv` 中，有 **26,011 条 (20.9%)** 样本的 `char` 字段包含多个候选字符（如简繁/异体映射列表）。虽然 `flux-full` 标签与 `jdj` 列表零硬冲突（`jdj_char_mismatch=0`），但其中存在“字面简繁混用/异体与 STD 不一致”风险，已在 `master.csv` 标记 `jdj_multi_char=1` 供 P1/P2 重点审查。
2. **评测集隔离 (`eval_test200.csv`)**：`eval200_id_overlap = 0`（零 ID 重叠）；P5 将进一步用感知哈希 (`dHash64`) 核查是否存在同真迹近重复泄露。
3. **重复与来源分布**：
   - `pixel_sha256`、`source_pixel_sha256`、`raw_scan_path` 精确重复均为 **0**；但同碑帖不同切图/不同扫描版本需在 P5 通过 `work_hash`（6,334 个目录）+ 感知哈希聚类去重。
   - `has_source_work = 113,272`（316 部作品，全部覆盖 `new` 组；`flux` 组 11,214 条无作品名，按 `flux:{source_dataset}:unknown` 归组）。
4. **9 槽覆盖极度不均衡**：

| 槽位 (`slot_name`) | 样本数 | 唯一字数 | 占总量 |
|---|---:|---:|---:|
| 颜真卿_楷 | 35,921 | 2,924 | 28.9% |
| 米芾_行 | 18,366 | 2,102 | 14.8% |
| 欧阳询_楷 | 18,182 | 1,891 | 14.6% |
| 王羲之_楷 | 17,014 | 1,361 | 13.7% |
| 王羲之_行 | 12,596 | 1,302 | 10.1% |
| 苏轼_行 | 11,253 | 1,951 | 9.0% |
| 黄庭坚_行 | 6,732 | 1,548 | 5.4% |
| 怀素_草 | 2,442 | 1,349 | 2.0% |
| 宋徽宗_楷 | 1,980 | 1,071 | 1.6% |
| **合计** | **124,486** | **4,067 (15,499 槽×字, 5,179 单例)** | **100%** |

## 3. 下一步（P1）

在 3090 上使用 32 核多进程对全量 124,486 张样本运行 `p1_screen_all.py`，完成基础图像质量、笔画几何（连通域/孔洞/EDT 笔宽/毛刺/断笔）、原始扫描分辨率与极性、Klein 畸变（留墨率/幻觉率/笔宽漂移/IoU）及 STD 字形 Dice 全量计算。
