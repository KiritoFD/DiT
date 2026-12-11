# 训练策略、超参数与恢复可信度

本页整理运行合同和经过实测的工程教训。具体训练指标按模型、数据与评测协议分别列在实验账本/结果文档；这里避免将一个系列的设置冒充全项目默认值。

## 经证据支持的实践

- **必须比较完整训练身份**：模型参数、CSV/latent manifest、Writer和Script remap、VAE scale/shift、采样/配对策略、初始化权重、optimizer/scheduler/EMA及resume种子共同定义run。短名和累计步数不足以复原实验。
- **训练step不是有效目标域曝光**：混合数据比例、null Writer dropout、跨Writer pair的采样比例会改变一个更新内的监督量。P125的名义75k更新不能等同75k个Top10有效条件更新。
- **恢复机制能精确对齐到保存边界，但不等于跨GPU位级复现**：style-matrix runner恢复模型raw/EMA、AdamW、scheduler、Python/NumPy/Torch RNG、epoch和采样offset，且严格核验父身份；但GPU架构、CUDA/cuDNN版本、BF16和编译内核变化可能改变后续浮点轨迹。
- **LR必须从resolved optimizer实值核查**：P75 style LR配置名映射错误，写在spec里的`lr_style_repr` / `lr_style_inj`未被旧代码按预期读取，实际落到legacy `1e-4`。配置文本不是运行时参数组的充分证据。
- **EMA不能代替raw或optimizer state**：成品评测通常使用EMA；resume必须同时还原raw权重、optimizer/scheduler和EMA。训练数据发生变化时先安全完成/停止训练，再改变数据合同。
- **显存不足应按定义微调microbatch/gradient accumulation**，同时维持global batch、每个样本权重及优化器更新边界；不得把microbatch误当global batch，也不能把有梯度累积的有效batch结果与不同global batch混作受控比较。

## 主要设置的实际范围

| 系列 | global batch / microbatch | optimizer与LR | EMA、保存与评测 | 边界 |
|---|---|---|---|---|
| 2026-10以前DiT/FM与U-Net主线 | 随模型/机器变化，曾有B192/288/512 | AdamW、warmup+cosine为常见配方；配置不同 | 不同run保存/评测间隔不同 | 需逐run ledger复原；这里不归纳成统一默认 |
| U100 P1/P2 | B512；full model | Backbone 1e-5、Writer/condition 5e-5；P1 warmup200、P2同继承适配；FM | 每5k保存评测，EMA沿继承 | 短名含历史pool替代与强STD连续性 |
| P125 | global/micro512；seed90；compile开启；无gradient checkpointing | P0初始LR 7e-5/100k计划；后段实际曾出现style LR回退1e-4；A/B/C修复后分组 | completion、identity、`.pt.done`链接 checkpoint SHA | P0实际终止51,323，P1仍从50k桥权重起步 |
| matrix64 S0–S8及J对照 | 目标有效batch512；micro按硬件测量 | AdamW `fused=True`；scratch与resume分组LR不同 | 固定计划边界，可用完整状态resume | 大部分旧S系矩阵为Top10/3 script；不能直接推到Top8/full-clean |
| Top8 flux-full 100k | B512，3090实测约0.80 step/s；微批继承对应run config | FM、S4 U-Net；weighted/slot sampler定义各阶段数据曝光 | 每2.5k保存与CPU EMA eval200fix；父SHA绑定 | slot reweight/后训练是新研究臂，分别建立identity |

上述是路线范围摘要。正式的每run LR、horizon、seed和配置均应在experiment_ledger按resolved config填写，不能从本表补猜。

## 配对、采样和辅助监督的恢复

S/J矩阵runner按global batch512预抽样Writer/Script dropout、FM噪声/时间和配对部分，再切microbatch；每份per-sample loss除以完整512，一次完成clip、AdamW、scheduler和EMA。续训使用epoch和样本offset恢复 `OffsetSampler`，并逐步保存RNG；这使边界恢复的样本顺序语义有记录。短探针/容量profile用合成张量，不产生科学训练权重。

`pair_fraction`表示数据/样本如何组成配对，不自动意味着pair辅助loss。U100 P2是同字同书体跨Writer采样、仍用普通FM loss；后来的`std_envelope_pair`同时改变了配对采样与Δv损失，无法把差异单独归因到任一项。要审计有效监督，应检查 resolved config、实际采样事件及loss梯度路径，而不是只看arm名字。

## 学习率、阶段边界与负面教训

1. **新增目标域监督通常与LR一起变化**。P125的P1在Writer监督开始处也切换阶段配方；后续ABC修复学习率字段和重启scheduler。因此曲线变化是联合处理，不能只归因训练步数或“是否预训练”。
2. **阶段内部step和外部累计step必须并列**。P125 P2文件名`120k`是遗留label，实际该段内部15k，外部累计约70k；P3的内部20k、累计约75k。K/A从P3A内部20k延长到实际43,429；不能把文件step误写成总曝光。
3. **中断边界要保留**。P0原计划在50k分叉，completion的requested实际是100k；该run于51,323步人为停止，P1使用另存的50k桥权重；A从20k续训至43,429/45k并产生完整checkpoint。它们是ABORTED/partial-to-plan，而不是按预期目标步数成功完成。
4. **评测吞吐不是训练吞吐**。某些续训调度在checkpoint边界先评测再开始下一stage，训练时间、GPU繁忙率和estimated wall time必须剔除评测、编译和save；速度用CUDA事件或同步的真实间隔，不用异步launch计时。
5. **更多机制未验证时不要排队自动推广**。LR重启、Writer-first、pair采样和新loss应有固定父checkpoint、可重建数据合同、短诊断和一项主要变量的对照。多个变化可用于工程探索，但只支持配方层联合结论。

## 断点与完成的证据等级

- **RUNNING**：带时间戳的训练日志/PID状态及最新GPU活动；过期快照不是当前运行状态。
- **训练完成与实验COMPLETED分开**：completion及checkpoint `.done`的step/SHA/size相符，证明训练达到记录边界；只有实验合同要求的评测也有匹配identity/complete证据时才把实验记COMPLETED。训练边界已到、但合同要求的评测缺失时记PARTIAL；不要求评测的训练合同可单独按训练边界判定。
- **PARTIAL/ABORTED**：记录requested与actual step、stop原因和最后完整checkpoint；若checkpoint已安全写入仍可用于后续研究，但不标目标计划完成。
- **TRANSFER DRY-RUN**：迁移计划和逐张量核对只证明权重变换；未启动的training不得进入已完成训练结果。
- **SMOKE/PROFILE**：性能、梯度连通或短步检查不算模型质量实验。

具体机制见 [style-matrix训练与恢复实现](../../../tools/style_matrix/runtime/train.py)、[优化器构造](../../../tools/style_matrix/runtime/common.py) 和 [EMA实现](../../../src/train/ema.py)。代码只用于解释现存实验合同，不表示本次修改过训练路径。

历史恢复、配置值及测量口径的原始材料见[U100 P1/P2对照](../../../ANALYSIS/p1p2_writer_aware_20261025.md)、[P125真实配方与误差修订](../../1031/03_TRAINING_TRANSFER_AND_DECODER.md)、[P125运行计划与检查点记录](../../../rescue_4090_20261105/small/_rescue_small_20261105/p125_20261030/serial.log)、[同机4090性能profile](../../../assets/infra_profile_20261017/summary.json)和[迁移/工程审计文件清单](../evidence/transfer_engineering_audit.md)。

## 12月专项的实际合同与状态快照

以下是[`latest_posttrain_20261206.json`](../evidence/latest_posttrain_20261206.json)在2026-12-06 21:57 CST的只读证据，不声称12月7日有任何任务仍运行。raw topology与area-matched两臂均由pair110@110k分叉5k，115k completion stopped=false且atomic `.pt.done` size/SHA匹配；112.5k、115k、115k+VAE9k各有N200评测complete。两臂parent/结构相同，target CSV/latent目录和新目标图不同，因此不是独立训练seed。

两份旧`resolved_config.json`继承`lr=6e-5, microbatch=256, warmup=1500`，但实际启动参数保存在identity.supervision：`lr=1e-5, micro=128, warmup=200, horizon=5000, unfreeze=local, pair_fraction=0, aux_count=8, t∈[.02,.30]`。[`train_sharp_arms.py`](../../../tools/posttrain_1205_special/train_sharp_arms.py)会在载入父optimizer后重设学习率与scheduler，按args.micro切片；Writer表征/注入LR为1e-5，U-Net decoder.2/output的backbone组为0.2×，VAE参数冻结。这些实际作用参数不能只从继承config读出。训练记录/EMA为.999，评测用EMA。

Decoder polish的计划为10k、B8×accum4、seed90、lr1e-5；实际捕获到日志9,150步与已发布VAE3k/6k/9k，未有10k contract_check。VAE9k随后完成的cross-eval证明该artifact被使用，不补齐Decoder训练终点。Mass-Ortho在同capture中run目录为空、无完成/评测；Flow-DPO仅代码/预案、没有已核验执行结果，不能把计划写成负实验。
