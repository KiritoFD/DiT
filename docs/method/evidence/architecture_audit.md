# 架构审计：已读取的证据源与冲突

本页记录架构审计直接检查的仓库路径，方便后来复核。文件内容可能包含历史总结、规划状态或已被更正的旧解释；不能仅按标题当作最终事实。

## 核心原始/结构化证据

- `docs/experiments/all_runs_20261005.csv`：499条历史运行登记。已统计`diffusion_type=flow`为412行，空值87行；空值不应自动解释成DDPM。
- `assets/ledger/points_all.csv`：616个评测点、34字段。按run+instance+set+step区分，不按短名合并。
- `docs/1028/raw/S0..S7/{result,batch,geometry,writer}.*`以及`docs/1028/raw/J0..J3/*`：逐字原始数值副本，目录README说明不含checkpoint/PNG。
- `docs/1028/metrics/S_full.md`、`J_full.md`和`writer.md`：原始数据的paired bootstrap与Writer评估汇总。
- `ANALYSIS/style_repr_injection_matrix_20261026/measurements/verification/S2-large.json`：S2-large短容量测试，capacity_only=true，没有科学checkpoint。
- `assets/d_20261101/oracle/oracle.json`和`assets/d_20261101/p05/p05.json`：100字latent诊断与P0.5逐字统计。
- `assets/infra_profile_20261017/summary.json`：指定硬件/软件栈上的短profile结果。

## 实现和配置

- `src/model/dit.py`、`src/model/modules.py`：DiT及现代Transformer算子实现。
- `src/unet/model.py`、`src/unet/blocks.py`、`src/unet/io.py`、`src/unet/configs/unet_deep_sym4_114m.json`：U-Net结构、模块和resolved config字段合同。
- `src/unet/style/representations.py`、`injections.py`、`interface.py`：S矩阵表示、注入和前向接线。
- `src/unet/joint/objective.py`：J/Decoder辅助目标实现。
- `tools/style_matrix/prepare/cold_start.py`、`matrix64.py`、`specs.py`：不同时间的实验编号映射。

## 直接阅读的历史解释/归档

- `docs/04_experiments/00_exhaustive_experiment_chronicle.md`
- `docs/archive/system_notes/12_experiments_archive_20260829.md`
- `docs/archive/system_notes/17_training_lineage.md`
- `docs/archive/system_notes/35_v10a_skel_cond_pretrain.md`
- `docs/experiments/2026-08-15-factorized-3cond.md`
- `docs/experiments/2026-10-03-twostage-archive.md`
- `docs/experiments/2026-10-19-unet-deepening-114m-and-convergence.md`
- `ANALYSIS/style_repr_injection_matrix_20261026/README.md`
- `docs/1028/README.md`、`generation2.md`和`raw/README.md`
- `docs/1031/06_RAW_DATA_RECONCILIATION.md`、`P0_LATENT_ORACLE.md`、`P05_TOPOLOGY_LOSS.md`、`GAR_DECODER.md`
- `docs/vae_latent_contract.md`
- `docs/TRAINING_RECIPES_S4_S5_K.md`
- `docs/reports/2026-09_to_11_full_cycle_review.md`
- `docs/105/05_flux_16ch_vae_breakthrough_and_roadmap.md`

## 确认的需要保留的身份冲突

1. **Flow年代：** 历史全周期报告把FM转向写在9月；8月29归档已有latent flow系列，499行记录中v8a/v9a/v10b实例亦见flow。应按实际run timestamp与resolved config重建，不用宏观章节日期覆盖。
2. **S1/S4映射：** 10月26实现报告阶段草案和10月27正式scratch/matrix64实现的S编号不同；正式50k结果按后者且结合实际resolved config解释。
3. **S5含义：** matrix64、早期style study和P125文档里的S5结构别名并不完全一致。真实身份必须是repr/injection字段+code snapshot；不能把短名作为架构身份。
4. **Decoder评估：** GAR记录发现旧D1b“新Decoder”评估实际为stock decoder no-op。应检查eval.json decoder_override并抽查生成PNG。
5. **VAE上限叙述：** 16ch历史报告包含很强的理论上限推断，但现已检查到的范围缺其逐样本机器可读底表/模型身份完整复核；数字仅作线索。
6. **结果vs因果：** Deep-Sym4高分是完整方案测量，结构、训练预算和其他合同相对Base多项变化；参数/深度/Gate中任一因素的纯因果效应UNKNOWN。

## 核心数值复核摘录

- S0/S1/S4同协议：S0 `.6027/.3395/.2859/2.627`；S1 `.5866/.3494/.2806/2.265`；S4 `.5988/.3405/.2951/2.299`（SSIM/LPIPS/Ink-IoU/Frag）。S4不是全指标获胜者，多个paired CI跨零。
- J2相对J0的187字面板：SSIM `.6198` vs `.6149`，LPIPS `.3150` vs `.3220`；单seed@5k。独立Writer分数和Skel-F1没有同步收益。
- K latent oracle：GT→VAE Frag `1.029`，K输出`2.657`，K latent re-encode/re-decode `2.606`，来自一个100字诊断。
- Deep-Sym4报告参数`114,003,044`；使用`.json`显示channels `[192,384,576]`、4 resblocks、batch512、SD VAE、长程85k记录。单方案结果不能估算纯规模贡献。

关联主题文档：[DiT](../models/dit.md)、[U-Net](../models/unet.md)、[条件](../models/conditioning.md)、[VAE/Decoder](../models/vae.md)、[规模与计算成本](../models/capacity_and_compute.md)、[时间线](../research/history.md)。
