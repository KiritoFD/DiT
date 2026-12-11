# docs/122 · 历史证据索引

日期材料以2026-12-04专题审计为止。当前服务与部署命令见[部署手册](../deployment/README.md)；规范方法、数据合同、指标和实验结论分别见[history](../method/research/history.md)、[data](../method/data.md)、[evaluation](../method/research/evaluation.md)、[results](../method/research/results.md)、[objectives](../method/research/objectives.md)。本目录不代表当前运行状态。

## 保留的日期证据

| 文件 | 保留内容 |
|---|---|
| [02_DATA_AND_PROTOCOL.md](02_DATA_AND_PROTOCOL.md) | raw selection 16,437 / binary 16,228差209（200 test、9 UNKNOWN）；cohort标签及数据身份。 |
| [03_RECENT_RESULTS.md](03_RECENT_RESULTS.md) | full-clean近期固定面板轨迹、sqrt-support数字、fixed16诊断及历史限制。 |
| [05_COVERAGE_AND_SOURCE_INDEX.md](05_COVERAGE_AND_SOURCE_INDEX.md) | 可定位的原始run、曲线、指标与硬件归属入口。 |
| [06_FOREGROUND_FM_RESULTS_20261203.md](06_FOREGROUND_FM_RESULTS_20261203.md) / [08 alpha.5](08_FOREGROUND_ALPHA05_RESULTS_20261203.md) | matched协议、95%字符簇CI与`accepted_model=false`。 |
| [07 极性/OCR审计](07_POLARITY_AND_CLEANING_AUDIT_20261203.md) | 保留原文：乘极性、literal标签及144行OCR pilot。 |
| [09 数据质量审计](09_DATA_QUALITY_AND_CLEANING_20261204.md) | 保留原文：full-clean启发式旗标、数据质量未知量和检查方法。 |

原始CSV/JSON、sidecar、机器结果与图像证据均另行保留。固定eval200曾参与调参，单seed配对CI不代表独立作品或训练seed；旧队列、GPU和PID快照不代表当前事实。
