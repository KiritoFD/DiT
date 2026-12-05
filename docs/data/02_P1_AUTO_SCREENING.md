# P1：全量 124,486 样本自动化质量与 Klein 畸变筛查

> 执行机器：`3090` (`1616e754d275`, 32 核多进程)｜耗时：`206.06s`｜脚本：[p1_screen_all.py](file:///g:/GitHub/DiT/tools/data_audit/p1_screen_all.py)
> 产物：`/root/Workspace/DiT/data_audit/quality_statistics/{p1_features.npz,p1_slot_stats.json,p1_flag_summary.json}`，并已将 `quality_flags` 写回 `manifests/master.csv`

## 1. 全量筛查概览（只打标、不删除）

对全部 **124,486** 张样本逐一计算了 **46 项**定量指标（涵盖清洗图极性/背景/留白/清晰度/Haar 高频、连通域/碎点/孔洞/EDT 笔宽/毛刺/断笔间隙、原始扫描分辨率与拓片反色、Klein 相对前处理的 IoU/留墨率/幻觉率/笔宽漂移、以及与 STD 字形的 64×64 Dice 相似度），并额外计算了 64-bit `dHash`（清洗图与原图各一）用于 P5 近重复聚类。

- **零任意标记样本 (`zero_flag_rows`)**：`31,302`（25.1%）
- **零缺陷标记样本 (`zero_defect_flag_rows`，排除信息标记 `F_RAW_RUBBING_INV` 与 `F_JDJ_MULTI_CHAR`)**：`96,473`（77.5%）
- **至少命中一项缺陷候选标记 (`any_defect_flag_rows`)**：`28,013`（22.5%）

## 2. 全量风险标记分布

| 标记 (`quality_flags`) | 类型 | 命中数量 | 占比 | 说明 |
|---|---|---:|---:|---|
| `F_RAW_RUBBING_INV` | 信息 | 73,606 | 59.1% | 原始扫描为黑底白字拓片（`raw_border_mean < 128`），恢复原图时须先反色 |
| `F_JDJ_MULTI_CHAR` | 信息 | 26,011 | 20.9% | `jdj` 原始表含多个候选字符（简繁/异体映射风险） |
| `F_INTERNAL_HOLES` | 缺陷候选 | 16,663 | 13.4% | 笔画内部小孔洞过多（`small_hole_count>=6` 或面积 `>=180`），含自然飞白/碑拓风化 |
| `F_KLEIN_THIN` | 缺陷候选 | 10,634 | 8.5% | Klein 清洗后中位笔宽相对输入变细（`klein_sw_ratio < 0.65`） |
| `F_FRAGMENTED` | 缺陷候选 | 5,669 | 4.6% | 微小碎点过多（`cc_tiny_25 >= 8` 或碎点占比 `> 6%`） |
| `F_RAW_TINY_RES` | 缺陷候选 | 2,715 | 2.2% | 原始扫描分辨率极低（`min(w, h) < 64`，集中在 `王羲之_楷` 2,285 张） |
| `F_KLEIN_BLOAT` | 缺陷候选 | 1,843 | 1.5% | Klein 清洗后笔宽异常增粗（`klein_sw_ratio > 1.45`） |
| `F_KLEIN_INK_LOSS` | 缺陷候选 | 1,314 | 1.1% | Klein 丢失原输入高置信墨迹（`klein_ink_retention < 0.85`） |
| `F_KLEIN_HALLUC` | 缺陷候选 | 1,275 | 1.0% | Klein 在原输入背景区凭空生成墨迹（`klein_hallucination_rate > 0.12`） |
| `F_STD_MISMATCH_CAND` | 缺陷候选 | 1,249 | 1.0% | 与 STD 64×64 归一化字形 Dice 处于槽内最差 1%（错字/异体/严重截断候选） |
| `F_OVER_INK_SLOT` | 缺陷候选 | 909 | 0.7% | 墨量超过槽内 p99 且 `> 0.38` |
| `F_KLEIN_LOW_IOU` | 缺陷候选 | 866 | 0.7% | Klein 与输入 IoU `< 0.60`（结构明显漂移） |
| `F_EDGE_ARTIFACT` | 缺陷候选 | 337 | 0.3% | 画布边缘存在独立邻字/边框连通域 |
| `F_UNDER_INK` | 缺陷候选 | 92 | 0.07% | 极低墨量（极细/残缺候选） |
| `F_BORDER_TRUNC` | 缺陷候选 | 15 | 0.01% | 笔画贴边截断（`border_ink_px >= 40`） |
| `F_COLOR_TINT` | 缺陷候选 | 11 | 0.01% | 清洗图残留彩色色偏（`rgb_max_diff_p99 > 15`） |
| `F_HEAVY_INK_50` | 缺陷候选 | 4 | <0.01% | 二值墨量 `> 0.50`（极端过墨/黑块） |
| `F_BORDER_GRAY` | 缺陷候选 | 1 | <0.01% | 边缘背景偏灰（`border_mean < 235`） |
| `F_INVERTED_POLARITY` | 缺陷候选 | 0 | 0% | 清洗图无整图反色（极性已统一为黑字白底） |

## 3. 关键洞察

1. **Klein 确实存在非零比例的结构篡改**：全量中有 `1,314` 张丢墨、`1,275` 张背景幻觉、`1,843` 张笔宽膨胀、`10,634` 张笔宽变细、`866` 张低 IoU。这证实了“不能盲信 Klein 清洗输出”的判断。
2. **`F_INTERNAL_HOLES` (16,663) 需视觉复核区分飞白 vs 风化碎洞**：不能一刀切当作坏图，否则会误杀自然飞白与枯笔。
3. **`王羲之_楷` 存在 2,285 张极低分辨率原图 (`min(w,h) < 64`)**：这是后续 P5 分级（绝不可进 Gold）的重点约束。

## 4. 下一步（P2）

已由 [p2_build_review_panels.py](file:///g:/GitHub/DiT/tools/data_audit/p2_build_review_panels.py) 在 3090 上渲染 20 张高分辨四联对照面板（11 张高风险缺陷面板 + 9 槽分层随机抽样面板，并建立 2,180 张分层审计索引），接下来逐张人工视觉核查并校准 P3/P5 判定规则。
