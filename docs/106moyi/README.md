# Moyi、容量阶梯与v66路由历史索引

本目录保留Moyi早期Flow Matching基线、DiT容量阶梯、v66表格路由和SkelNet局部研究的原始配置、日志、评测与图像。此页只给出经协议约束的结论导航，机器可读指标以 [`moyi_experiments_summary.csv`](moyi_experiments_summary.csv) 为准，运行身份见 [规范experiment ledger](../method/experiment_ledger.csv) 中指向本目录的行。

## 可支持的历史观察

- **12通道联合潜空间没有显示出优于4通道的收益。** 本目录summary在自身旧 `eval200_fixed` 摘要中记录Moyi 12ch@50k SSIM `.5935`、LPIPS `.3724`、Skel-IoU `.0177`；Moyi 4ch@50k为`.5949/.3678/.0161`，4ch@80k为`.6085/.3489/.0235`。这些是各自原生checkpoint/评测记录，不代表严格同训练合同的现代复现。
- **数值身份存在来源冲突。** `docs/107/02_model_benchmarks.md`记录另一张原生N=187协议表中12ch@50k SSIM `.5764`。协议/源指标文件未完成逐样本身份闭合，因此`.5935`与`.5764`并列保留，不合并为一个确定值。这里的4ch对比也只能适用于各自来源记录。
- **容量阶梯记录了更大的S/2、Sp/2和B/2运行。** summary记有S/2@10k SSIM`.5408`、Sp/2@20k`.5606`、B/2增强@40k`.6039`/LPIPS`.3292`/Skel-IoU`.0294`及v66路由@150k`.5955`/`.3367`/`.0257`。其数据、训练时长、增强、模型容量和评测身份不同，不能据此声称单因素容量因果。
- **旧SDE采样报告的“默认/免费午餐”结论已撤回。** 原始报告和扫描CSV保留在[`../experiments/2026-10-08-sit-sde-sampler-investigation-and-sweep.md`](../experiments/2026-10-08-sit-sde-sampler-investigation-and-sweep.md)。该报告已说明早期漂移实现有错误，CFG联合扫描并非各指标一致最优，v68所用C2OT也不能证明更正SDE适用；不要据旧编年文案修改现行4090/3090服务采样配置。

## 原始证据入口

- [`moyi_experiments_summary.csv`](moyi_experiments_summary.csv)：12行标准化基准摘要，包含每行原始指标来源路径。它是报告索引，不替代CSV指向的指标JSON/评测批次。
- `moyi/results/`：Moyi 12ch与4ch运行的配置、日志、指标和step图。80k阶段Poster见[4ch终点海报](moyi/results/moyi_top10_rf_4ch/posters/eval_step_0080000.webp)。
- `DiT/experiments/ablation_phase_a/`与`DiT/experiments/capacity_ladder/`：RMSNorm与容量阶梯的原始运行。B/2@40k指标来自`capacity_ladder/results/tier3_b_aug/20261006-025311-cap_tier3_b_aug_10h/evaluations/eval_40000/metrics_40k.json`。
- `v66_tables_condroute2456/`与相关`v63*`目录：路由及time-gate运行的配置、日志、poster CSV和评测文件；未带终态证据的运行仍属partial。
- `recurrent_skel_refine/`：局部细化样例的poster/metrics，不能外推为全局部署收益。

## 阅读定位

历史问题演进与旧结论边界见[方法库研究历史](../method/research/history.md)和[DiT章节](../method/models/dit.md)。全部旧运行身份与状态应查规范ledger及其来源证据，不以此目录旧README的排行榜措辞替代原始协议。

展示海报保留0k、每5k节点及12ch 68k／4ch 80k终点，共32张无损WebP；转换逐图验证尺寸、色彩模式和解码像素完全一致。118张其余1k中间展示海报已删除，原PNG均可由Git恢复，逐图SHA及替代关系见[清理台账](../maintenance/cleanup_manifest.csv)。原始`eval_ours200fix`样本、GT、CSV/JSON、配置、生成脚本和运行日志保持原样；日志中的旧PNG路径记录的是当时产物。
