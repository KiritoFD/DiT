# 2026-12 后训练与宋徽宗诊断

本目录保留 1205 全数据后训练、Clean57k、Sharp4、Qwen拓扑筛查及其独有的合同和视觉/失败记录。共同指标口径和跨臂身份由[规范结果页](../method/research/results.md)汇总，数值仍以链接的CSV/JSON为准。`eval200`是复用开发面板，所有结论均无第二训练seed或独立测试。

## 已核实结论

- `pair110@110k`在复用200项面板的SSIM、LPIPS、Ink-IoU上领先parent；这不是独立测试的“最佳模型”认定。宋徽宗楷9字和草12字未显示同步获益，且草书是未训练槽。
- `clean57k@115k`相对pair110的Ink-IoU下降、Frag上升且墨量下降；完整分组数值和协议见规范结果页的[Clean57k条目](../method/research/results.md#clean57k-合同与分组结果)。
- Sharp4中FFT训完115k，heldout matched panel没有整体胜过pair110；Pixel只有112.5k快照、训练在113,890停止；LPIPS与50k臂未启动。[状态和评测口径](../method/research/results.md#sharp4完成部分停止与未启动)。
- Qwen整字拓扑重绘筛查未通过无损修复标准。面积匹配只调总墨面积，不能校正字符/笔画拓扑。[筛查协议与mix50身份](../method/research/results.md#qwen-image-21-turbo筛查协议运行身份与边界)。

## 原始报告

| 文档 | 独有内容 |
|---|---|
| [01 · 1205整体结果](01_STATUS_AND_RESULTS.md) | 四臂顺序、完整全局指标/CI、故障修复与证据等级 |
| [02 · 宋徽宗21项分析](02_HUIZONG_ANALYSIS.md) | 精确支持表、分书体原始均值和逐字Poster观察 |
| [03 · 归因与实验计划](03_ATTRIBUTION_AND_NEXT.md) | 结论边界及下一轮实验建议 |
| [04 · 复现来源](04_PROVENANCE.md) | checkpoint与评测身份、文件清单、复现步骤和协议限制 |
| [05 · Clean57k报告](05_CLEAN57K_RESULTS_20261206.md) | 训练日志归因、各子组bootstrap全区间和决策记录 |
| [06 · Sharp4队列](06_SHARP_4ARM_QUEUE_20261206.md) | 队列排雷、臂合同、Poster选样与provenance |
| [07 · Qwen修复筛查](07_QWEN21_REPAIR_SCREEN_20261206.md) | 四提示词/形态筛查、运行速度、面积匹配过程与图表路径 |

## 代表图

- 1205：[宋徽宗楷9项评测](huizong_eval_kai9_20261205.png)、[9项训练目标](huizong_train_20261205.png)。
- Clean57k：[宋徽宗楷9项](clean57k_huizong_kai9_poster_20261206.png)、[怀素草25项](clean57k_huaisu_poster_20261206.png)。
- Sharp4：[固定20字FFT对照](assets/sharp4_partial/sharp_partial_common_20.png)、[宋徽宗楷9项FFT对照](assets/sharp4_partial/sharp_partial_huizong_kai9.png)。它们不是Pixel或未启动臂的结果。
