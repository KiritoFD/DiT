# 2026-10-05旧编年史档案索引

> 本页属于`20261005_slim`历史快照，不是当前训练计划、运行状态或统一模型排行榜。
> 旧版全文自称覆盖74组实验，曾按纪元重复展开run配置、checkpoint表和研究叙事；这一口径不等于74项已验收训练。
> 2026-12-10按项目收尾要求压缩重复叙述与指标表，保留图片路径和来源入口；原图、兄弟专题及原始CSV/JSON未改动。

## 当前解释与原始记录

- [现行编年史入口](../../../04_experiments/00_exhaustive_experiment_chronicle.md)：按研究问题定位早期DiT、STD、SkelNet和后续主线。
- [研究历史与勘误](../../../method/research/history.md)、[DiT方法史](../../../method/models/dit.md)：解释不同代数据、模型和评测合同的适用范围。
- [方法入口](../../../method/README.md)、[评测边界](../../../method/research/evaluation.md)：区分内容、Writer身份、墨迹几何、未见字和审美结论。
- [499行原始运行登记](../../../experiments/all_runs_20261005.csv)：历史run/config/checkpoint字段；失败、smoke与无评测记录均包含在内。
- [616点评测记录](../../../../assets/ledger/points_all.csv)：按原路径和协议保留的历史测点，不以step推断训练完成。
- [870点早期曲线原表](../../../experiments/all_runs_curves_20261005.csv)：另一来源集合，不与616点合并计算实验数。
- [规范实验身份账本](../../../method/experiment_ledger.csv)、[来源关联](../../../method/source_links.csv)、[账本判读](../../../method/experiments.md)：当前身份和状态解释。

旧文“彻底解决开集”“天花板”“八大死胡同”等断言没有统一匹配的对照矩阵支持，不能从版本号或跨协议曲线推出因果排序。
图片中的旧标题和数字保留为当时报告证据；解释须回到run、父checkpoint、数据/VAE/latent、seed及逐样本协议。

## 原位保留的九张图

### 历代Strict轨迹

![历代Strict SSIM轨迹](imgs/curves_timeline_milestones.png)

旧v10b–v21轨迹汇总。各点可能使用不同Seen/Strict合同，不能视为相同条件的质量前沿或已证明的架构进步。

### v21阶段遥测

![v21阶段遥测](imgs/curves_v21_live_telemetry.png)

v21-skelnet-200k在5k–25k附近的历史面板，不表示当前进程或终态；细节见[原位v21专题](04_v21_skelnet_telemetry.md)。

### Seen与Strict差异

![Seen与Strict差异](imgs/curves_seen_vs_strict_gap.png)

旧74组报告中的Seen/Strict散点，用于回溯当时的泛化诊断；不证明样本来源隔离、协议匹配或独立测试。

### 沈周小样本适配

![沈周小样本适配曲线](imgs/curves_fewshot_comparison.png)

历史100样本适配、初始化与学习率配方的观察；不把少量运行推广为全部书家的风格分布结论。参见[旧小样本专题](02_fewshot_adaptation.md)。

### 失败路线对照

![历史失败路线对照](imgs/chart_falsification_comparison.png)

保留旧“证伪”图用于定位失败实例；其技术路线、数据和训练合同未完全匹配，不能据此永久排除方法。参见[旧失败登记](03_falsification_registry.md)。

### 书家embedding扩展检查

![书家embedding扩展检查](imgs/callig_emb_ext_quality_report.png)

旧embedding扩展的质量检查图；模型身份和评测范围以[旧主表](01_master_leaderboard.md)及原始run记录为准。

### 字体候选预览

![字体候选预览](imgs/font_candidates_preview.png)

这份782,242字节PNG与[规范候选图](../../../../assets/results/font_candidates_preview.png)逐SHA相同；两条路径本轮均保留，不把预览当成书法生成评测。

### 75k跨代样例

![75k跨代样例](imgs/step75k_cross_generation_strict_poster.png)

历史跨代Strict样例面板，保留原始画面以回溯；同一步数不保证相同数据、参数量、VAE或训练曝光，不能单独归因架构。

### v24推理扫描

![v24 150k推理扫描](imgs/v24_150k_inference_sweep_poster.png)

v24@150k的历史推理设置扫描图；采样设置只属于该模型和当时协议，不覆盖当前4090/3090服务默认值。

## 保留与复核边界

九张图保持原路径、尺寸和像素；八张在本次检查的`docs/`、`assets/`、`ANALYSIS/`范围内没有逐字节副本。
唯一确认的重复是上列字体预览，V21遥测图还被同目录专题引用。图片是否值得进一步压缩或删除需单独审计，不能由本页篇幅缩短推出。
当前服务、模型、VAE和STD身份只以[部署文档](../../../deployment/README.md)为准，本历史索引不提供运行或恢复指令。
