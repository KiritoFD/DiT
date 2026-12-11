# 仅3090的自主后训练：2026-12-03

仅使用现有3090，保护在途任务并保留有效权重；不访问4090，不传输大资产，
不新增图片或latent哈希检查。之前100k→103k的sqrt格采样试验已完成，
没有证明总体优势。本轮只检验目标图前景加权FM，不改采样或网络结构。

## 已封存合同

父点为flux-full@100k，恢复raw、EMA、optimizer、scheduler和RNG完整状态。
两臂各训练100000→103000，batch512/micro256、seed90、原WeightedEpochSampler、
1000步采样epoch、200步warmup及半峰值LR restart、相同EMA。
对照为空间权重全1；处理为 `normalize_mean(1 + 2*occupancy)`，occupancy来自
真实目标256PNG的8×8均值池化，大小32×32。目标依赖加权会改变FM风险，
加权FM标量大小不能直接作为生成质量比较。

训练后串行运行父点、control、foreground三套官方3090 GPU eval200：
EMA、Heun50、CFG1、固定噪声。`compare.py`检查身份和协议、5000次字符簇
配对区间、支持度及未训练槽位分层；副作用门槛见[分析协议](report/ANALYSIS_PROTOCOL.md)。
全部匹配评测完成后再运行[固定GT/历史poster](report/README.md)与
[CPU容差骨架诊断](analysis/README.md)。eval200反复参与历史选择，属于诊断面板，
不支持独立泛化或书家风格提升的结论。

## 当前已核验执行

14:06发生助手错误中断（非用户停止指令），中间checkpoint102516已保留并用于恢复。
用户再次明确要求持续推进，队列84941于14:32:03接续。control103000与foreground-alpha2 103000均正常完成，
两臂端点原子发布。队列随后依次完成parent/control/treatment三套官方3090GPU评测；
标量配对判据及后续容差骨架分析均已完成。Scalar gate判regressed：Ink-IoU提升、但LPIPS/SSIM和ink calibration明显恶化。完整表格与真实poster读图见[docs/122结果报告](../../docs/122/06_FOREGROUND_FM_RESULTS_20261203.md)。

真实3090烟测通过：compile、batch512/micro256，三次反传和一次optimizer更新；
全1权重与普通FM loss完全一致，最大梯度差7.3e-12，处理权重loss及梯度有限。
这只是烟测证据。端点诊断使用正确Top8VAE合同 `z=(raw-shift)*sf`，
解码 `z/sf+shift`，不能复用旧版错误尺度探针。

评测CSV没有逐行`eval_noise_seed`；CPU固定Generator seed0按源CSV行序构造
完整噪声张量，三臂共用相同CSV、噪声、Heun50、CFG1、batch16、EMA及STD-soft
sigma0.65。samples记录里的global seed是另一个metadata字段，不是初始噪声seed。

实时状态见[活动goal](../../.agent_goal.md)、[训练记录](../../training.md)、
[checkpoint台账](../../ckpts.md)、[当日记录](../../1203.md)。


## Fixed16 decoder-gradient diagnostic (2026-12-03)

`decoder_gradient/prepare.py` freezes the exact non-cursive training sample identities after checking the current train CSV, official eval200 exclusion, literal OCR triage, fixed28 exclusion, raw100k parent publication, PNG dimensions, latent shard ID/name index, STD literal keys, and model remaps. The resulting immutable `spec.json`/`audit.json` live at `assets/flux-full/posttrain_1203/decoder_gradient_fixed16/` on3090 and are archived locally at `assets/posttrain_1203/decoder_gradient_fixed16/`. CPU identity audit reads no latent values, uses no CUDA, and does not hash images, latents or weights.

`decoder_gradient/run.py` is the follow-up mechanism probe: at the identical 16 conditions/noise/t values it compares FM and `.01` frozen-decoder RGB L1 gradients in three time bins and makes equal-relative-step virtual parameter updates from the raw100k weights. FP32 with TF32 disabled is registered for score sensitivity. It saves statistics only; no optimizer step, training checkpoint, acceptance decision, or generalization claim. The selected OCR-confirmed rows are still training data and are not an independent evaluation set.
