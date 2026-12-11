# 1205 full-clean后训练：合同与执行记录

本页保留四臂的实验设计、执行顺序、故障修复和状态边界。整体均值及5,000次字符簇配对区间已集中于[规范研究结果](../method/research/results.md#1205-full-clean四臂完整开发面板)；宋徽宗原始21项和精确格支持见[02](02_HUIZONG_ANALYSIS.md)。

## 队列合同与顺序

四臂从同一`flux-full@100k`完整状态父点出发；实际执行顺序**1A→1B→4→2**。旧台账中的“Arm 3”是顺序编号，不是规范候选编号。

| 候选 | 干预 | 本批dated状态 |
|---|---|---|
| 1A `std_envelope` | 全U-Net续训；FM空间权重为`normalize_mean(1+1.5×Gaussian(input STD))`，不用目标图权重。 | 10k完成，103k/110k评测完成。 |
| 1B `std_envelope_pair` | 1A + 25%跨书家同字同体pair抽样 + 共享noise/STD/script的Δv辅助损失。 | 10k完成，103k/110k评测完成；联合干预，不是纯Δv消融。 |
| 4 `decoder_polish` | 冻结U-Net，只训VAE decoder后两级up_blocks和输出头；L1+LPIPS+crispness+ink calibration。 | 本文20:37记录8,100/10,000，不能代表当前终态。后续状态由completion/评测证据裁定。 |
| 2 `mass_ortho_mid` | 全U-Net FM + `t∈[.25,.65]`美学梯度，mass-neutral投影、PCGrad、范数限制。 | 本文初始计划列为queued；后来证据见规范研究结果的NOT TESTED/NOT VERIFIED条目。 |

Flow-DPO不在这次队列。decoder polish改变VAE，训练合同不同于全模型U-Net后训练，不能作为同类臂横比。

## 评测合同

- 源面板`assets/remote96_eval_20261121/eval/eval_test200.csv`，200唯一ID、固定行序。
- EMA U-Net、Heun50、CFG1、batch16；固定行序noise tensor。
- 全U-Net臂在103k/110k评；decoder臂使用同一100k U-Net并另记VAE override。
- 指标为SSIM、LPIPS、ink-SSIM、Ink-IoU、strict skeleton-IoU、component ratio、holes、soft-ink与GT soft mass。
- `eval200`是已反复使用的开发面板；无第二seed或独立holdout，不是独立最终测试。

**设备元数据勘误：** `tools/posttrain_1203/evaluate.py`将`identity.device`硬编码成`3090_gpu`；本队列实际在4090运行。checkpoint、CSV、行序、噪声和指标核验有效，设备字段不能用于机器归属。

## 运行与故障记录

- 首次env103k评测因直接执行脚本发生`No module named 'src'`；修复仓库根`sys.path`并改用`-m tools.posttrain_1203.evaluate`。
- 重拉前发现`paired_loader`未清除`train_args.pair_fraction`，resume会`ValueError`；修复后对剩余三臂做2-step/落盘及`--vae-path`冒烟。
- 本文记载的14:06历史中断由错误status操作触发，control从102516完整状态恢复，属于1203线，不改变1205合同。
- 本文20:43 decoder状态及ETA是当时观测快照，不等同训练completion。终态须有checkpoint和complete/eval身份支持。

## 解释边界

- pair110不是独立测试最佳或已接受最终模型。
- pair110改善不能单独归因Δv；配对抽样也变化。
- Frag变化本身不识别断笔、粘连、阈值与近空原因。
- 200项near-blank变化不证明全量鲁棒性。
- 计划/排队/训练中记录不是结果；后续终态与不同数据合同见规范研究结果页。
