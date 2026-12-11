# DiT路线：输入表示、动力学与可归因边界

## 研究问题

项目早期用DiT回答两个不同的问题：离散字符类别能否支持生成；如果推理时提供任意字符的空间字形，模型能否把字形转成目标书家的书法。后来的闭集字表路线又用于探索高保真上限。两条任务合同不同，不能把闭集高分当作开放字生成能力。

历史DiT运行至少有pixel-DDPM、latent-DDPM、latent-FM、离散factor table、STD/骨架空间输入、增强/REPA、Calli-VAE等并行支线。网络名（如DiT-2Cond）只描述可实例化结构，不代表每个run开关都相同：部分`v10a`接glyph/skeleton条件，某些`v10b`记录禁char条件，v68闭集使用table条件，而v70路线改STD。每个run的`resolved_config`/旧run登记才是输入身份，不能按阶段名推出一个统一输入合同。

## 演进与可核验结果

| 时段/系列 | 实际方向 | 证据允许的结论 |
|---|---|---|
| 2026-08 factorized 3Cond | 147,841行、93,738 distinct三元组、35,516,430配置格、观测triple coverage .264%，singleton observed triple 81.98% | 这是高组合稀疏任务动机；不是Top10或后来canonical数据合同。来源：[任务/执行结果](../../../docs/experiments/2026-08-15-factorized-3cond.md)。 |
| 2026-08早期像素实验 `s2–s11` | DiT及DDPM，试字符/书家因素与结构损失 | 旧像素评测口径；不能与latent时代SSIM比较。结构损失在当时特定实现中未形成可靠净收益。 |
| 2026-08后期 `s12–s14` | latent DDPM | 发生过DDPM latent训练，但旧分数和之后flow评测不可直接拼接。 |
| 2026-08后期 `s15/s17/s18/s20` | latent Flow Matching路线已存在 | 8月29日归档明确记载s15/s17/s20用flow；因此“9月才从DDPM迁到FM”是错误时间线。 |
| 2026-09初 `v8a/v9a/v10` | 原始运行登记显示这些实例已标`flow`；条件探索从char-ID转向STD glyph/骨架 | 能证明当时存在相应配置与训练运行；不能把每份后来的总结中所有零样本主张视为独立复验。 |
| 2026-09中后 `v11–v20`、SkelNet和两阶段 | FM、空间glyph注入、表征和两阶段分支并行探索 | 后来的全周期复盘发现条件、评测、数据和调度混杂；版本号不代表一条严格受控的单变量序列。 |
| 2026-10上旬 `v54–v80` | 暂时转向char/writer/script表格条件建立高保真闭集基线，再继续检验STD开放条件 | `points_all.csv`同一`eval200fix`实例显示v68@200k SSIM 0.614868；v70 STD路线@65k为0.553535。此对比在架构、条件、数据配方与训练时长上均不匹配，只能说明历史观察，不估计纯条件因果效应。 |

### 早期运行身份与结论边界

早期s1–s32有`results/5script/`与`results/main/`两类运行树，登记表含配置路径/模型、模型step/指标，但较多checkpoint和source snapshots曾在2026-08归档清理中删除。现存实例如`s15_ws_flow`、`s17_s_flow`以及`s20_midcommon_s_flow_v2`有resolved config和日志副本：8月后半Flow Matching已在跑，不能用旧“9月首次切FM”概述。数据/书体组合、pixel/latent VAE、评测CSV和cfg/NFE差异大，SSIM绝对值不能一行排序。旧system registry称s15当年模型在多writer/数据源更困难集合上分数较低，与小集合高分不矛盾。

早期多因素factorized 3Cond (2026-08) row table有147,841图行、93,738 distinct observed triples、35,516,430个理论组合、约0.264% coverage，81.98% observed triples为singleton。早期像素代已有pixel DDPM与factorized condition；8月后段同时有latent DDPM与Flow路线。离散Character identity在训练支持外没有embedding观测；项目因此引入连续的标准字形/骨架空间输入，而非证明“DiT做不了开集”。

早期详细运行台账是[499行原始登记](../../../docs/experiments/all_runs_20261005.csv)，原始评测轨迹是[616点指标表](../../../assets/ledger/points_all.csv)。两者保留历史身份，不能按短名去重。2026-10-31的[原始数据复核](../../../docs/1031/06_RAW_DATA_RECONCILIATION.md)指出仅v68@5k就有两个instance；选用后续完整轨迹的instance `20261006-192021`时，v68/v70/v72的SSIM依次为：

| step | v68字表 | v70 STD | v72 Calli-VAE |
|---:|---:|---:|---:|
| 5k | 0.522465 | **0.534108** | 0.524689 |
| 30k | 0.549509 | 0.545722 | **0.584405** |
| 50k | 0.570074 | 0.549561 | **0.599918** |
| 65k | 0.583309 | 0.553535 | **0.603436** |
| 200k | **0.614868** | — | — |

5k时STD模型领先，随后落后；v72同时改变VAE、latent合同、增强与其他配置。曲线支持“训练时间和合同会改变量级”，不支持“STD从一开始学不会”或“VAE单独贡献+0.03”。

## DiT中实际检验过的结构

早期DiT代码及配置包含离散class embedding、glyph token/additive或Cross-Attention、AdaLN/AdaLN-Zero、条件dropout、分路条件融合，以及RMSNorm、SwiGLU、2D RoPE、QK-Norm和SDPA等实现。`v10a`记录的是将骨架latent作为字形条件的主干预训练；`v10b`/后续STD运行则有`no_char_cond=True`的实例。不能把DiT-2Cond的名称误读成每个运行都实际使用char条件。

旧实验文档曾把全层Cross-Attention、现代算子或12通道结构输出分别称作“根因/解决方案”。现有证据并非统一底座下完整配对消融：模型、数据、合同、训练预算和评测集合均变动。`docs/107/02_model_benchmarks.md`里的MoYi原生n187协议表给12ch特定配置@50k SSIM .5764、4ch@50k .5949，并注明12ch较慢；只否定该具体配方明显占优，不否定所有额外通道或结构目标。另一份`docs/106moyi/README.md`同样50k指标记为12ch .5935、4ch .5949，且其训练/报告名字和协议背景不同。两组文档转录存在12ch绝对值差 .017，未以本地机器可读共同逐样本manifest闭合前，本章分别保留来源值，不强合并成一个数字。

历史模型容量跨过XS/S/M/Sp/WS/B/L/XL以及后期U-Net 72–127M。具体参数口径、容量边界及配对归因见[参数与计算成本](capacity_and_compute.md)。训练数据、条件结构、patch、VAE和训练预算同时变化，因而没有“DiT无效，U-Net有效”的匹配架构定论。

### 可重取的DiT-XL初始化权重

旧XL路线使用的公开 `DiT-XL-2-256x256.pt` 不是当前S4服务依赖；当前训练树与评测主路径有其它实验合同。该权重曾留存在 `data/pretrained/pretrained_models/`，属于公开初始化基座，不是项目自有训练终点。清理该缓存后，官方来源与固定恢复路径为：

```bash
mkdir -p data/pretrained/pretrained_models
wget -O data/pretrained/pretrained_models/DiT-XL-2-256x256.pt \
  https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-256x256.pt
```

`src.utils.download.download_model()`现使用同一查找与下载位置；要改变保存位置时，须同时更新调用该权重的旧XL配置与恢复路径。此恢复命令只重取原始公开权重，不恢复旧实验checkpoint、评测或代码快照。

### 监督与训练合同演进

DiT loss曾有DDPM noise prediction、latent FM velocity MSE、多通道Canny/骨架联合输出、REPA/DINO feature alignment、OT/C2OT endpoint coupling、SDE sampling。500k级v11多通道配方、局部结构预测和现代算子并非独立证明某一种设计最好；v68 v4增强+C2OT+Sp容量+batch改变，而v66表格更小模型，不能因v68高分归因某一变量。后续48节点2×2特定C2OT消融报告在对应因子组四指标均负且移除该旧项；这是该定义/合同的负向结果，不能推广到所有OT或FM耦合。REPA常用0.03配置的严格净贡献未在所有代统一拆出。

两阶段`v24–v45`是失败教训而非架构定理。2026-10-03归档检查出stage1字符ID曾固定为0，`eval_blend_alpha=.5`将预测骨架与标准骨架混合，部分“predskel”分数不是纯预测输入；即使修正，单图骨架SSIM较好也可能伴随更低IoU。需把这类旧指标从干净生成排行榜剔除，而非删除历史记录。

## 当前架构判断

| 判断 | 等级 | 边界 |
|---|---|---|
| 仅char-ID不能作为未见Unicode的直接输入接口 | STRONGLY SUGGESTED | 这是条件接口的支持集限制；不等于DiT架构本身不支持开放字。 |
| 空间字形必须在某处保留其空间坐标信息 | STRONGLY SUGGESTED | 全局池化系列出现结构错位的记录与后续多尺度空间条件设计相符；不同实验并非一个完整匹配矩阵。 |
| Flow Matching在项目后期成为主训练目标 | VERIFIED | 499行登记中412行`diffusion_type=flow`，8月旧运行日志也有flow系列；不能据此宣称FM在严格匹配下全面优于DDPM。 |
| DiT不如U-Net | NOT ESTABLISHED | 未找到跨架构等模型规模/数据、同初始化信息、等曝光、同VAE与同评测协议的充分配对研究。 |
| RoPE、RMSNorm、QK-Norm、SwiGLU是收益来源 | NOT ESTABLISHED | 这些算子多为同一版本组合变化；缺少足以拆开每一组件的净效应证据。 |

因此，DiT史的稳妥结论是：项目用它探索了条件的输入形式、开集/闭集任务差异和生成动力学；不能从历史最高分、失败实验或版本编号推出架构排序。现有原始数据也不足以重建每个早期run的seed、实际代码快照、所有超参、checkpoint哈希和有效评测N。

## 原始证据

- [早期运行CSV](../../../docs/experiments/all_runs_20261005.csv)：499行；字段包括配置路径、run、checkpoint和评测摘要。缺项以空值保留。
- [早期实验编年史](../../../docs/04_experiments/00_exhaustive_experiment_chronicle.md)：曾汇总13阶段、157系列、499组运行；其因果措辞需要由原始记录复核。
- [2026-08-29旧运行和口径说明](../../../docs/archive/system_notes/12_experiments_archive_20260829.md)：像素/DDPM/latent/flow阶段及跨口径警告。
- [v10a实现和评测身份](../../../docs/archive/system_notes/35_v10a_skel_cond_pretrain.md)。
- [两阶段错误归档](../../../docs/experiments/2026-10-03-twostage-archive.md)。
- [结构化历史测点](../../../assets/ledger/points_all.csv)及[同口径复核说明](../../../docs/1031/06_RAW_DATA_RECONCILIATION.md)。
- [早期5script因素任务/监督及SMOKE记录](../../../docs/experiments/2026-08-15-factorized-3cond.md)、[两阶段影像与条件偏差勘误](../../../docs/experiments/2026-10-03-twostage-archive.md)。

## UNKNOWN

早期部分run的seed、实际执行时解析配置与后来保存的resolved config是否逐项相同、有效N/训练字符并集、checkpoint实体和SHA、代码快照、精确训练GPU与独立测试身份尚未全部恢复。旧报告中的“彻底成功”“绝对正确”“严格证伪”不作为这些缺项的替代证据。
