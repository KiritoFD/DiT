# 参数规模与计算成本

## 结论

历史模型容量、profile速度和生成质量没有统一匹配矩阵。参数或短测吞吐不能替代同数据、同评测、同训练预算的对照。每个数字必须绑定设备、模型、global/micro batch、精度、compile、checkpointing和计时范围。不能把跨代SSIM/FLOPs或异机step/s排成全局榜单。

## 参数规模

| 模型/组件 | 参数量 | 身份与边界 |
|---|---:|---|
| DiT XS6/2、XS/2、S320/2、S/2、M/2 | 17.93M、23.25M、23.96M、33.89M、42.52M | 三表模型参数实测，不是逐checkpoint runtime复算。 |
| DiT Sp/2、WS/2、B/2、L/2、XL/2 | 59.14M、88.65M、131.17M、458.58M、675.51M | 报告实测；L/2源码注释约340M错误。 |
| 旧DiT 36M/48M | 名称或估值 | 不能与实测table config混用；48M也见generic预训练计划。 |
| U100-Base / DiC-U100 | 72.09M / 75.83M | DiC另加残差条件门和多尺度模块，不是宽度纯放大。 |
| U100-Deep-Sym4 | 114,003,044 | 配置/报告参数；同时改深度、gate及训练曝光。 |
| matrix64 S/J backbone | 114,011,012 | S2-large profile backbone计数，不等同科学checkpoint总参数。 |
| S2-large新增repr/injection | 268,288 / 346,368，总计614,656 | `capacity_only=true`，5步profile，无质量评测/科学checkpoint。 |
| S9 | 127,561,960，Writer branch 13,558,916 | 5步机制probe须和S9@50k训练评测分开。 |
| K generator / GAR decoder | 约114.6M / 49.5M | P125/A谱系；Decoder不是生成器净增量。 |

Top10 S4与Top8构建快照记总模型115,679,940；S/J probe的114,011,012是backbone数，不能互换。参数还没有按统一代码版本和checkpoint SHA对全部历史权重重新逐张量审计。

## 设备身份

| 节点/别名 | 证据 | 边界 |
|---|---|---|
| 4090 | 2026-12-06远端query：RTX4090、24,564 MiB | P125、ABC-A、matrix64 S0/S4、decoder及后训练；为时点快照。 |
| 3090 | 同日query：RTX3090、24,576 MiB | Top8 V4/V5/full-clean及100k续训；不能代替4090吞吐。 |
| 48 | 当次NVML mismatch，proc只确认RTX4090型号；旧报告称48GB、46GiB allocated，也出现49.14GiB总量 | memory.total/改卡证据缺失，显存容量UNKNOWN。 |
| 96 | 2026-11交接称双RTX4090 48GB；新8启动仅`CUDA_VISIBLE_DEVICES=0` | 实际是单卡进程，不是双卡DDP；本轮无法刷新机器状态。 |
| 历史A100等 | 个别评测/推理记录 | 评测设备不能替代训练设备归属。 |

## 有条件吞吐观测

| Run/profile | 设备与负载 | 实测 | 可解释范围 |
|---|---|---|---|
| Deep-Sym4 | 报告Node48、B512，有效batch512 | 85k约14h、1.74–1.75 optimizer step/s、20.47/49.14GiB | 容量字段冲突，非当前硬件测量。 |
| S/J 114M容量probe | RTX4090、global512/micro224、非compile | 5次测量约1.038 step/s、reserved20.08GiB | 短probe，不是质量run。 |
| DiC-U100 | 75.83M；另Node48报告B512 | B768约1.71 step/s；48节点约2.76 step/s | Torch版本2.5.1+cu121与2.14.0+cu126，不横向排名；MFU/FLOPs未统一重算。 |
| v88 | RTX4090、width384、B288稳态 | 3.50 step/s、约1,008 samples/s | 对应该DiT/FM profile。 |
| REPA异步A/B | 20-layer×384、B192、80步、w=.03 | 4.25→5.12 step/s，+20.5%，缓存批次逐位相等 | profile工程收益，不等同完整训练轨迹复现。 |
| Guided compile | RTX4090、20L×384、B192、wREPA=0、80步 | 5.40→5.72 step/s，compile冷启约8min | 只限这组profile。 |
| matrix64 S4 | RTX4090、B512/micro512、compile、约114M U-Net | 50k约32,644秒、末段约1.53 step/s、allocated约21GiB | 单run，需区分保存、编译和评测墙钟。 |
| matrix64 S5 | 旧48节点、报告称RTX4090/48GB、B512 | 85k阶段速度依任务变化 | 设备容量身份存在矛盾。 |
| new8早期快照 | 标称双4090容器，实际只见GPU0、B512/micro256、compile off | 180步约0.91 step/s、约24,964MiB | 非稳态，不能称双卡训练或外推。 |
| Top8 full100k | RTX3090、B512 U-Net | 2026-12-01 snapshot约0.8055 step/s；CPU eval200约1,774s/200图 | 不与4090不同数据/阶段profile横比。 |
| 4090后训练profile | 短步候选 | env约1.60、pair约1.28、mass-ortho约.42、decoder约.74 step/s | 容量profile，不是模型质量胜负。 |

另一个v90 profile是RTX4090、B288的DiT合同，不与114M U-Net B512比较。报告至少分列模型架构、优化步数、吞吐窗口、global/micro batch、精度、compile、checkpointing、训练/eval/IO时间、allocated/reserved及真实GPU型号。

## 归因与下一步

Deep-Sym4同时加深ResBlock、关闭residual gate并改变训练曝光和schedule；85k相比Base55k，数据顺序与seed也未完全匹配。不能将指标差异归因于“114M比72M更大”。S2-large只证明614,656参数支路能在B512/micro224短程前反向和EMA更新，不能证明生成质量。

跨3090/4090续训是checkpoint谱系，不自动成为硬件速度对照。microbatch切分可能改变内核与浮点轨迹。未来规模实验至少统一起点、数据/latent/Writer曝光与评测合同，并分别比较等优化步和等总FLOPs预算。没有覆盖全历史的逐checkpoint容量重算，也没有可信全局参数Pareto前沿。

## 证据

- [三表参数报告](../../../docs/107/02_model_benchmarks.md)、[Deep-Sym4配置](../../../src/unet/configs/unet_deep_sym4_114m.json)与[收敛报告](../../../docs/experiments/2026-10-19-unet-deepening-114m-and-convergence.md)。
- [S2-large原始JSON](../../../ANALYSIS/style_repr_injection_matrix_20261026/measurements/verification/S2-large.json)与[矩阵计划](../../../ANALYSIS/style_repr_injection_matrix_20261026/README.md)。
- [U-Net扩展实测](../../../docs/experiments/2026-10-18-unet-progress-and-dic-scaling.md)、[基础设施profile](../../../assets/infra_profile_20261017/summary.json)、[S9 probe](../../../docs/1028/generation2.md)。
- [P125配方](../../../docs/TRAINING_RECIPES_S4_S5_K.md)与[后训练profile](../../../assets/posttrain_1203/bench_4090.json)。
