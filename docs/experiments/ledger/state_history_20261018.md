# 2026-10-18 历史 state 索引

> 这是从旧 `state.md` 收缩出的历史快照索引，不是当前任务状态、队列、机器负载或运行计划。旧文本中大量 PID、ETA、排队指令和“正在运行”描述均已过期，不能照此启停任务或引用为现状。当前状态见[根 state](../../../state.md)；规范身份和结论见[实验方法与账本](../../method/experiments.md)及[研究历史](../../method/research/history.md)。

## 快照范围与证据层级

该快照覆盖 2026-10-09 至 10-18 的 DiT、U-Net、Calli-VAE、SDE/OT、增广、评测基础设施与 48 节点清理。它记录了多次相互替代的调度指令，不能把它们拼成一个执行方案。

| 原内容 | 现在的权威入口 | 保留的历史信息 |
|---|---|---|
| 实验身份、状态定义、跨合同比较限制 | [统一实验账本说明](../../method/experiments.md)与三张规范CSV | 当时的审计过程、矛盾和未决来源 |
| 早期 DiT/C2OT/增广/VAE 结果 | [研究历史](../../method/research/history.md)、[108指标台账](../../108/03_metrics_ledger.md) | 被后续证据修订过的判断只作历史线索 |
| SDE公式、漂移错误与数值验证 | [SDE技术简报](../../../docs/sde_analysis_brief.md) | 公式推导与可复现数值以该简报为准 |
| VAE、A0–A4增广和训练对照 | [10月13日技术附录](../2026-10-13-vae-and-related-changes-technical-appendix.md) | 指标、曝光预算及单变量边界以附录为准 |
| 10月18日两节点运行快照 | [live_snapshot JSON](live_snapshot_20261018.json)和下文索引 | JSON里的PID/运行状态只代表其`checked_at`时刻 |
| Writer CFG读取与协议局限 | [writer CFG快照](writer_cfg_snapshot_20261018.json) | conditions SHA为空的缺口不可补猜 |

## 10月18日运行身份与边界

### 4090：v92A 32×256阶段A

- 历史 run：`assets/results/v92A_32L_w256/20261018-012637-v92A_32L_w256`；隔离工作树为当时的 `scratch/v92_32l_20261018_01`。
- 对照起点为实际 v90B 20×256 / 4 heads / patch2 配置，不是20×384模板。变更为32层、宽256、4 heads、patch2，并将零基条件路由改为5/10/15/20/25。实测参数38,810,806。
- 配置 `stage_a.json` SHA-256：`d34e4647aeda181560e52b660708d674a7bb445ab9733aee878952ff51127918`。隔离部署沿用远端 v90B 源码，仅 `src/model/dit.py` 有Python源码变化；这不是本地训练器整体升级。
- 当时阶段停止点改为100k，scheduler horizon保留200k；达到阶段停止点后计划验证完整checkpoint再完整状态续到200k，不自动启动Stage B。80步GPU预检约6.03 step/s、21.43GiB；该短测不能证明长期吞吐、质量或收敛。
- 2026-10-18 03:47快照记录运行至约48.7k；这是中途读数，不能当终点。此前v90B最后日志159.8k、最近完整checkpoint150k。该截面没有 v92A 终点评测结论。
- 详细配置、检查门、源码来源及续训边界见[v92A实施说明](../../../src/train/configs/v92_32l/README.md)和[live snapshot](live_snapshot_20261018.json)。

### Node 48：72M U-Net与Writer-only分支

- 基线架构为latent CNN U-Net，channels `[192,384,576]`、每尺度2个ResBlock、72,088,676参数；B512、seed90、LR 6e-5、EMA .999、每5k评测/存盘。历史计划把30k raw checkpoint分叉到累计100k。
- 2026-10-18 03:47快照的baseline run为 `assets/results/unet_connectivity_100000/baseline_resume/20261018-030921-Unet-flow`，日志到35.9k；父checkpoint是旧60k计划目录中的`0030000.pt`。快照记录父checkpoint SHA-256 `d3927af324042deea8b630b53c6f23adb2eb5f2ad1c80c0268ba214a36a88fb1`，它是起点权重身份，**不是配置SHA**。本地快照没有保存该Node 48配置文件SHA。
- 队列计划包含原结构baseline与`G_writer_only`扩展分支：Writer-only rank16新增scale/shift；旧Adam slots与EMA按参数名扩展迁移。快照时只有baseline有运行读数；不据此声称Writer分支已启动或完成。
- 同日出现过25k→60k组合消融与后来的30k→100k baseline/Writer-only指令；它们是先后替代计划，不可合并成一个已执行矩阵。完整时间截面见[live snapshot](live_snapshot_20261018.json)。
- 19项Writer-only实现/迁移小型CPU回归通过，涵盖旧参数前向保持、梯度、checkpoint重载、dropout/CFG-null等；这是功能检查，不是GPU吞吐或生成质量证据。细节见[U-Net调制说明](../../../docs/models/unet_modulation.md)。
- `residual_cond_gate`是另一项预实现提案，零初始化时增益为1；当时明确**未部署、未入队**。旧式Skip32/Decoder[3,3,2]/STD门控组合也有不同状态，不能用后续候选反推本快照执行过。
- 结构开关与受控迁移边界见[连贯性消融配置说明](../../../src/unet/configs/connectivity/README.md)。

### EMA故障修复的独立U-Net运行

- 独立修复run：`assets/results/Unet_ema_fixed_100k/20261018-020505-Unet-flow`，从完整20k raw恢复optimizer/scheduler/RNG并重建EMA；累计目标100k。此run不能和上面的queue阶段当成同一运行实例。
- 根因为compile训练模型参数名前缀与裸EMA不匹配，旧更新静默零匹配；因此历史5k/10k/15k/20k EMA图实际来自初始化EMA，不能用于架构结论。修复为包装名归一及完整配对校验。
- 训练入口回归为5项通过。20.1k真实checkpoint确认214/214 EMA张量变化；N=187原生浮点评测SSIM .57444、LPIPS-VGG .35783、Ink-IoU .28588、Frag 2.3996。它较20k raw多100步且LR horizon不同，不能把差值全部归因EMA。
- 终点与恢复证据见[EMA修复审计](../../../ANALYSIS/unet_ema_fix_20261018.md)。此前错误评测和VAE映射缺口见[10月18日U-Net审计](../../../ANALYSIS/unet_20261018.md)；跨模型曝光匹配限制见[对照报告](../../../ANALYSIS/unet_vs_dit_20261018.md)。

## 早期实验结论中已经修订的部分

- v72相对v68同时改变VAE和语料；早期同step优势不能单独归因Calli-VAE。后续样本匹配、VAE往返上限与指标更正见[研究历史](../../method/research/history.md)和[108指标台账](../../108/03_metrics_ledger.md)。
- 48节点C2OT/增广消融只有相同batch、数据合同与调度的配对差值可以解释对应变量；同step与同曝光可能给出不同结论。完整口径和A1–A4结果见[技术附录](../2026-10-13-vae-and-related-changes-technical-appendix.md)。终值Poster为[七臂增广全景图](../../../ANALYSIS/aug_family_100k.png)。
- VAE顶带测量曾出现训练内外定义不一致；冻结与posterior mode、DINO/物理配方等历史判断之后均有修订。不得沿用本快照早期的“v72错误归因”或“高频已修复”描述作当前结论。
- SDE曾先发现漂移实现缺少score修正，并有方差ODE与端到端复验；之后的分析又修订了“统一free lunch”“SDE一律降低HF”和后验宽度因果叙事。公式、完整数值和最终限制只见[SDE简报](../../../docs/sde_analysis_brief.md)。

## 评测、实现与工程教训

- **比较预算**：跨batch必须同时报告训练曝光量；匹配step不等于匹配样本。对照前核对数据ID、checkpoint、VAE/scaling、STD、sampler、CFG、SDE、seed和评测图身份。
- **检查工具有效性**：旧审计曾因pyflakes未安装或compileall隐藏错误而产生假通过。先做可解析性门，再做lint；必需工具未运行时标UNKNOWN。当前启动前实现与历史实测见`tools/preflight.py`及相关审计记录。
- **避免错图错标签**：重复使用评测results目录可能跳过采样并复制残留图；评测每次使用唯一输出目录，核对图像ID与指标CSV。
- **身份与恢复**：记录run目录、配置、checkpoint marker/hash、EMA状态、数据/VAE身份和停止原因。名称或step相似不构成同一运行实例；部署代码快照与本地checkout也不可混为一谈。
- **吞吐**：Node48 batch512与4090 batch192不可直接比较steps/s；短编译基准、模型MFU及评测时长分开记录，不把各自加速比例相乘。
- 对应自动门、实测读数及失败样例见[infra测量报告](../../../docs/infra-1015-measurements.md)、[修复报告](../../../docs/refactor-report-2026-10-16.md)和上列U-Net报告。

## 10月16日前后记录索引

### v88、v89与评测基础设施

- v88 Writer×Glyph rank32路线终点、指标曲线和“未超越v84A成熟基线”的边界见[v88/v89完成报告](../2026-10-15-posttraining-and-v88-review.md)与[Infra 10月15日测量](../../../docs/infra-1015-measurements.md)。本页不再复列当日平台点表。
- v89独立256D风格编码器在训练集拟合明显，但跨字符/来源泛化不够，不能直接接入生成模型作风格教师；样本隔离及指标见[v89独立报告](../2026-10-16-v89-style-encoder-complete.md)。
- 评测路径优化在10月16日测试把N=187单次评测从178–194秒降至73–87秒（约2.4×）；这是评测时长测量，不与训练吞吐加速相乘。细项见[Infra报告§10](../../../docs/infra-1015-measurements.md)。

### 10月14–15日Node48结果回传与清理

历史记录称48节点结果包包含2,122项文件（JSON/CSV/Python/日志等），核心A1–A4、消融、v71/v80/v81/v83/v84A结果及Moyi材料在当时完成本地回传与SHA核对。它是当时状态记录，不保证这些归档在当前文件树中的位置或完整性；本页不代替逐资产清单。

该次远端清理记录提及移除已回传的中间checkpoint、已编码latent后的增广原图、重复VAE权重、旧打包与中间采样图，保留14个核心终点、评测与代码；报告当时估计释放约145GB。该数是2026-10-15的历史节点，不应与本项目4090 Workspace清理账或当前剩余空间相加。移除范围详情仅在本快照和48端旧`ckpt_manifest.txt`追溯。

## 当前导航

- 当前研究解释：[方法库](../../method/README.md)、[方法结论](../../method/research/history.md)。
- 规范运行身份/证据：[统一实验账本](../../method/experiments.md)、[experiment_ledger.csv](../../method/experiment_ledger.csv)、[evaluation_observations.csv](../../method/evaluation_observations.csv)。
- 当前或最近远端状态必须另作新鲜采样；本文件和两个2026-10-18 JSON均为封存历史记录。
