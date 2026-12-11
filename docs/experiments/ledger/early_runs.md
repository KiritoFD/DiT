# 早期499次运行登记索引

这份旧路径原为`all_runs_20261005.csv`的逐行Markdown展开，已收缩为索引页。原始CSV保留499行及76列，包含成功、中断、smoke、失败、配置缺失和旧评测协议记录。此处不再复制同一组表格值。

- [499行原始运行表](../all_runs_20261005.csv)：完整run_id、原始路径、配置与原协议指标。
- [870点原始曲线表](../all_runs_curves_20261005.csv)：逐run、step、SSIM、MSE记录。
- [规范实验台账](../../method/experiment_ledger.csv)：按当前方法库schema关联run身份、证据级别和边界。
- [来源关联](../../method/source_links.csv)及[评测观察](../../method/evaluation_observations.csv)：区分历史登记与逐协议结果。
- [全局实验历史摘要](../../method/experiments.md)：解释status、run粒度和不可合并边界。

历史CSV以E5登记快照处理；空值、命名冲突及原评测协议保持原样。不要把499行解释为499次完整成功训练，逐项结论请以更高等级run证据为准。
