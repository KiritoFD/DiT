# Sharp4队列合同、终态与partial图 provenance（2026-12-06）

本页保留规范结果页不重复展开的执行合同、Step0排雷及图像选样来源。跨候选数值与trained/aborted/not-started结论以[规范Sharp4条目](../method/research/results.md#sharp4完成部分停止与未启动)为准。

## 目标与合同

回到124,486行、9槽full-clean；不加入宋徽宗草书，也不使用clean57k子集。目标是检验锐化/补实/感知目标是否改善细笔，且监控欠墨和碎裂。

| 臂 | 父点→目标 | 解冻 | 干预 |
|---|---|---|---|
| `freq_sharp_pair110` | pair110@110k→115k，5k | 全模型 | W(G)+25% targeted Δv+latent 2D FFT高频加权FM |
| `pixel_sharp_complete` | pair110@110k→115k，5k | R2+I1、decoder.2/output | `t∈[.02,.30]`，Sobel/Laplacian、core-fill、crispness、单侧over-ink保护 |
| `lpips_aesthetic_struct` | pair110@110k→115k，5k | 同pixel | 低噪LPIPS-Alex、EdgeGram、Radon-CDF及单侧over-ink保护 |
| `from50k_freq_sharp` | full-clean@50k→60k，10k | 全模型 | 同FFT臂，检验起点余量 |

共同设置：batch512/micro128、EMA .999、warmup200、固定噪声EMA Heun50/CFG1；短臂评112.5k和115k，50k臂评55k和60k。FFT峰值LR2e−5；pixel局部LR3e−5且decoder tail为0.2×；50k FFT峰值LR3e−5。

## Step0工程排雷

- 检验了clean57k梯度代理符号、decoded-to-ink极性和Top8 SF/SHIFT合同。
- 旧PCGrad存在FM空间权重不一致、chunk和selected-count重复归一化问题，新队列没有复用该实现。
- clean57k的12,393个重编码latent均值/std `.1766/1.1064`，44,681个复用latent `.0729/1.0453`；因此锐化队列退回full-clean以隔离数据版本差异。
- 新pixel/perceptual direct-backprop路径通过2步真实冒烟；这只是代码冒烟，不表示训练臂完成。

## 实际状态

- FFT臂110k→115k完整，5,000步耗时67.6分钟，1.234 step/s；112.5k/115k checkpoint与eval已落盘。matched heldout并非优于pair110，见规范结果表与`docs/handover/assets/final_ckpt_eval/metrics_summary.csv`。
- Pixel臂先在111,740遇`ReferenceBank`缓存`KeyError: 205277`；修复后续训，在113,890停止。112.5k是有效原子snapshot；113,890不是checkpoint或完成里程碑。
- LPIPS与from50k臂未启动；不能把未执行实验描述成算法负结果。

## Partial Poster provenance

误取的`eval200fix_poster.png`是200列自动图，不适合当前比较。人工排版的20字竖排固定同一idx的`GT / pair110 / FFT 112.5k / FFT 115k`，每格记录SSIM、Ink-IoU、Frag并验证GT像素一致。

- [20字Poster](assets/sharp4_partial/sharp_partial_common_20.png)，行级来源及远端原图路径：[provenance JSON](assets/sharp4_partial/sharp_partial_common_20.json)。
- [宋徽宗楷9项评测Poster](assets/sharp4_partial/sharp_partial_huizong_kai9.png)：固定评测行95–103；seen/unseen按`(宋徽宗,楷,字)`精确格计数，大于0为seen、0为unseen；同字其他槽另列。
- [宋徽宗训练目标9例](assets/sharp4_partial/sharp_partial_huizong_train9.png)：原图、早期Klein、当前full-clean目标和恢复候选v2；GT不是模型输出，v2尚未验收。

这些是小型诊断图，不代替N=200或final heldout评测，不覆盖Pixel/LPIPS/50k臂。独立的10例几何搭桥是CV候选，不属于Sharp4训练臂：仅暗化像素、10/10连通块数下降，平均Frag 1→.742，改动像素.954%（max1.768%），但mean merged_components=1.40且T-junction可能错连；人工复核前不得自动写回训练目标。其[Poster与指标](assets/cv_bridge_10/)保留在资产路径。
