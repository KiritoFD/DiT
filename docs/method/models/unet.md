# CNN U-Net主线：内容底座、条件支路与解码器

## 当前模型合同

后期主干是直接预测`[B,4,32,32]` latent Flow Matching velocity的CNN U-Net。它不是骨架预测器，也不是DiT外壳。配置可实例化32²/16²/8²特征金字塔，采用GroupNorm/SiLU、残差卷积块、瓶颈attention与encoder/decoder skip；STD-soft经过独立多尺度卷积路径输入，Writer/Script/时间提供调制条件。源代码见[`src/unet/model.py`](../../../src/unet/model.py)、[`src/unet/blocks.py`](../../../src/unet/blocks.py)和[`src/unet/io.py`](../../../src/unet/io.py)。

其中S矩阵包装器[`MatrixUNet`](../../../src/unet/style/interface.py)让旧内容通路始终读取Writer-null，只向新增表示/注入支路提供实际Writer；不能将基础`LatentUNet`的共享Writer调制描述直接套给S4。它仍以Script、时间和STD驱动内容通路，并在middle/decoder接入Writer条件。

U-Net和DiT之间的历史比较不是控制变量实验。U-Net的卷积局部性、多尺度通道、数据、latent/VAE、条件、训练预算都和大部分早期DiT研究不同，不能只凭后期结果宣布架构胜负。

## 规模与效果轨迹

| 配置/实验 | 参数量 | 可核验结果 | 结论范围 |
|---|---:|---|---|
| U100-Base | 约72.09M | 旧报告在eval200fix@55k：SSIM .6017，LPIPS-VGG .3317，Ink-IoU .3192，Frag 2.679 | 特定数据、seed、SD-VAE、Top10与Heun协议下的基线。 |
| DiC-768 | 75.83M | 旧报告同路线某50k对照SSIM .6047、LPIPS-VGG .3312、Ink-IoU .3234 | 相比基线的训练/门控/多尺度适配并非逐项受控；参数增加本身未被隔离。 |
| U100-Deep-Sym4 | 114,003,044 | 报告中@75k SSIM .6132、LPIPS-VGG .3228、Ink-IoU .3309、Frag 2.145；@85k为.6129/.3209/.3378/2.153 | 报告称同一eval200fix、CFG1、Heun50；是深度+训练配方综合结果，不能把全部增益归因于深度、宽度或关闭门控。 |
| S/J条件矩阵的S底座 | 114,011,012 backbone | 见下方正式50k S矩阵 | `num_res_blocks=4`, channels `[192,384,576]`、同Top10合同下的条件机制筛选。 |
| K/S4/P125及后续专线 | 约114–115M生成器 | 多阶段迁移与后训练，各自有独立身份 | 不同writer支持、数据、remap和训练历史，不能合并成Deep-Sym4同一模型。 |

## 完整S/J研究范围（按短名与执行状态拆开）

| 家族 | 可确认的设计/状态 | 结论边界 |
|---|---|---|
| S0–S8 (matrix64/Top10) | repr×injection候选：S0 R0/I0，S1 R0/I1，S2 R0/I2，S3 R1/I2，S4 R2/I1，S5 R3/I1，S6 R0/I3，S7 R3/I3，S8 R2/I3。全有同代scratch/50k或后补endpoint记录；S/J原始JSON覆盖S0–7，S8原始summary及图片归在后续`docs/1031/SUMMARY_METRICS.md`等。 | 如上S0–S7指标表只对其100字val100 snapshot；不能把所有S臂套S4/K checkpoint合同。S8@50k `.6001/.3429/.2837/2.676`未超S0，LocalCNN×DynamicConv未形成可信综合收益。 |
| S9 | 新增独立Writer residual branch；127.56M architecture/preflight；后来有50k训练和val100/187复评。 | 50k val100 `.59814/.34543/.27672/2.381`，187 `.6023/.3362/.3101/3.323`，属不同面板。val100未超S0、187不能跨面板排名。受控S9-FM/Pair研究与S0/S4加熟练曝光计划不全部完成。 |
| S10 | 连续几何/EDT/方向/宽度/曲率条件的提案与原型。 | 若只存在spec/prototype、梯度标定则状态是PLANNED/PROFILE；不当正式性能arm。后续stage各有不同身份，按ledger。 |
| S11 | Writer-query local-attention方案与48机器运行快照。 | 根目录training.md中早期“约44.3k/50k”是2026-10-29时间快照；是否含正式终评须追该run的final completion/eval标记，不能从该快照称最终best。 |
| J0–J3 (第一代Deep85/Top10) | J0原Decoder图像监督baseline；J1为一类loss控制；J2解冻Decoder并加强重建；J3解冻Decoder的不同重建/平衡配置，组内187面板、短程5k。 | J2/J3改善SSIM/LPIPS；没有同步Writer或骨架收益。适用数据和Deep85父点合同，非12月Top8 decoder-polish。 |

单次5k点上的loss下降不能证明J系列收敛；该批比较应保留各J臂既有父点与训练合同。对骨架指标，精确IoU易受中心线对齐影响，应同时报告tol-F1及固定容差，而不能将single-run精确IoU直接解读为完整结构质量。相关历史采样和结果边界见[实验结果台账](../research/results.md)。
| J4–J7 (G2 generation2) | 新内部编号G2J4–G2J7；图像支路截断或保留U-Net梯度并加Writer/STD调制，均有5k运行门槛/结果。 | 10-29报告同187 seed0，S9/J4-J7差异很小、自动晋级selected_pair为空；训练字direction面板不是187个留出字风格泛化。旧J4–J7不可与初代同名内部号合并。 |

完整评测数可从[S_full](../../../docs/1028/metrics/S_full.md)、[J_full](../../../docs/1028/metrics/J_full.md)及[后续summary](../../../docs/1031/SUMMARY_METRICS.md)按面板、评估实现和时间划分；generation2实现文件含“5步容量短测”及“正式训练5000步”不同记录，只有实际run对应completion和评估CSV可以定状态。[Top10 S4配置摘录](../../../docs/1201/evidence.json)明确pair_fraction=.3、Strong STD；[Top8 V5运行spec](../../../assets/top8_clean_v5_train_20261128/spec.json)是fixed STD/pair_fraction=0，12月pair arm又重新定义采样，均不是一个配方。

Deep-Sym4的[报告](../../../docs/experiments/2026-10-19-unet-deepening-114m-and-convergence.md)主张85k训练完成和Node 48 RTX4090执行；[配置](../../../src/unet/configs/unet_deep_sym4_114m.json)显示batch512、seed90、LR 6e-5、cosine、EMA .999、SD-VAE、Top10增强数据。该结果报告的某些“全面SOTA”“决定性突破”“深度是原因”语句超出配置对照能支持的范围，方法库仅保留原值及合同边界。

## S0/S1/S4正式矩阵：Writer×STD表示与注入

正式scratch矩阵的映射以[`cold_start.py`](../../../tools/style_matrix/prepare/cold_start.py)、[`matrix64.py`](../../../tools/style_matrix/prepare/matrix64.py)及训练配方为准：

| Arm | 表示 | 注入 | val100@50k：SSIM / LPIPS / Ink-IoU / Frag | Writer Top1（100例） |
|---|---|---|---|---:|
| S0 | 32D Writer向量→8 tokens | 全局AdaGN | **.6027 / .3395 / .2859 / 2.627** | 63% |
| S1 | 同一全局Writer向量 | 空间AdaGN | .5866 / .3494 / .2806 / 2.265 | 53% |
| S4 | Writer向量调制各尺度local CNN，CNN输入对应STD特征金字塔 | 空间AdaGN | .5988 / .3405 / **.2951** / 2.299 | 62% |

`S0–S7`原始值来自逐臂复制的[机器可读原始JSON](../../../docs/1028/raw/S0/result.json)、[S1](../../../docs/1028/raw/S1/result.json)、[S4](../../../docs/1028/raw/S4/result.json)和[配对bootstrap汇总](../../../docs/1028/metrics/S_full.md)。配套[Writer评测](../../../docs/1028/metrics/writer.md)以source-balanced的留作品ResNet原型进行比较，GT ceiling仅86%（S协议）；它是相对识别器而不是审美裁判。

正式S0→S1配对表以正数表示改善（lower-is-better项反向计分）：SSIM收益为`−.0162 [−.0262,−.0076]`、LPIPS收益为`−.0099 [−.0165,−.0039]`，两项都显示S1变差；Frag收益`+.3612 [−.0284,+.8241]`的区间跨零。故空间调制单独替换全局调制没有一致质量收益；较低Frag也可能来自墨宽/粘连变化。S4与S1比较同时换了表示结构，不能将S4恢复内容质量归功于Spatial AdaGN单独起效。S4相对S0的配对改善量为SSIM`−.0040 [−.0112,+.0035]`、LPIPS`−.0010 [−.0070,+.0055]`、Ink-IoU`+.0093 [−.0068,+.0260]`、Frag`+.3273 [−.1601,+.9016]`；这些区间均跨零，故S4是不同指标的折中，不是全面冠军。

该矩阵使用单seed、100字val100；[正式matrix64分工](../../../tools/style_matrix/prepare/matrix64.py)为4090安排S0/S1/S4/S6/S8，48节点安排S2/S3/S5/S7。此处是计划/代码分工，实际执行设备须逐run核验。[raw副本说明](../../../docs/1028/raw/README.md)仅保证结果JSON和逐样本CSV，PNG、checkpoint实体和源码快照不在该副本；其他目录仍保留部分Poster。目录内step结果需与训练身份文件关联后才能做最终审计，报告中的50k不能替代每条具体训练run的`.done`/SHA证据。

## 更大模型和后续条件变体

S/J实验在同114M底座上引入writer-only支路，用以冻结旧Writer路由并隔离新条件。S5@50k的独立Writer分数点估计略高（Top1 63%、margin .1017），但对S0/S4的微小领先不足以在100字单seed上排序。S矩阵各变体也曾有旧编号：较早[`analysis README`](../../../ANALYSIS/style_repr_injection_matrix_20261026/README.md)在准备阶段把S1/S4赋予其他R/I组合；实际cold-start和matrix64后来重新映射。S5在不同文档与P125还出现不同架构别名；身份应读每条run的resolved config，而不是短名。

后续`S9`增加独立Writer残差通路（配置/实现记录报告127,561,960参数，其中Writer分支13,558,916），S9-Pair、S10几何输入等经历准备和短probe；项目10-29暂停报告显示pair/距离场未完成验证。S/J总结记录S9 50k有实际生成评测但未达到S0；G2J4–J7各5k视觉/指标重合，未有候选通过自动decoder晋级门。2026-10-28[`generation2.md`](../../../docs/1028/generation2.md)、[队列schedule](../../../docs/1028/schedule64.md)、[结果/暂停复核](../../../docs/1029/RESULTS_AND_PLAN_REVIEW.md)须互相印证；不因spec中写有后续50/75k就称run完成。

## 架构可支持的结论

- **VERIFIED（实现合同）**：当前U-Net有独立多尺度STD空间编码和time/Writer/Script通路；模型代码可复核。输入条件存在并不自动证明模型有效使用它。
- **STRONGLY SUGGESTED**：空间定位信息与全局身份信号承担不同职责；S1单独空间调制退化、S4局部表示与空间注入联合后恢复，是交互机制的线索。
- **NOT ESTABLISHED**：局部CNN、通道宽度、残差块深度、Gate开关任一单因素导致全部指标改善；无多seed、严格独立字符和逐模型完全匹配数据/曝光的完整设计。
- **NOT ESTABLISHED**：CNN U-Net优于DiT的一般结论。不同路线的任务合同和训练年代差异很大。

## 失败结果与修订

低Frag不能单独当作补笔或连贯性改进：S1笔宽/GT约1.234，伴随SSIM、LPIPS、Ink-IoU及Writer信号下降；旧矩阵海报中其低Frag对应变粗和相邻墨迹合并。独立地，拓扑指标`frag`是断笔与粘连双向错误的净结果，必须配合过分裂率、合并率、墨量、笔宽和逐字图像检查。S矩阵的样本是筛选性机制研究，不足以评价所有书体与稀有字。

## 原始证据

- [S/J原始逐臂结果](../../../docs/1028/raw/README.md)，[S统计表](../../../docs/1028/metrics/S_full.md)，[Writer面板](../../../docs/1028/metrics/writer.md)。
- [研究当时的实现/执行状态](../../../ANALYSIS/style_repr_injection_matrix_20261026/README.md)（含准备计划，须区分于完成运行）。
- [正式编号映射](../../../tools/style_matrix/prepare/matrix64.py)、[scratch映射](../../../tools/style_matrix/prepare/cold_start.py)。
- [S4/S5/K实际配方与step修订](../../../docs/TRAINING_RECIPES_S4_S5_K.md)。
- [U-Net结构和112/114M配置](../../../src/unet/model.py)、[配置](../../../src/unet/configs/unet_deep_sym4_114m.json)、[收敛报告](../../../docs/experiments/2026-10-19-unet-deepening-114m-and-convergence.md)。

## UNKNOWN

没有为所有历史DiT/U-Net端点恢复一致的硬件实测参数统计、激活显存、FLOPs和同墙钟曝光。旧模型报告中的真实运行机器、精确seed/训练源码commit、旧别名对应的封存权重身份仍需`.done`、identity与SHA复核。不能由config里写的GPU名替代真实设备日志。
