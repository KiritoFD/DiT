# 评测协议与指标

每个结果必须绑定数据身份、checkpoint hash/step、VAE合同、评测CSV及其hash、生成参数、设备、指标实现版本和样本数。跨数据版本、脚本、处理管线、采样预算或聚合方式的数字不放进同一严格排行榜。

## 固定面板不是独立测试集

近期Top8 eval200是200张图、192个不同Unicode字符的开发面板，19个字符在训练集全局未出现。它曾用于V5难例权重和后续实验判断，因此即使固定噪声、固定图像、成对bootstrap，也只能用于同一面板上的诊断。它不提供独立作品留出，也不估计训练seed方差。

纯数据full-clean中zero/low/high精确格支持分别为80/61/59；zero进一步混合了槽内留字和未训练writer×script槽。评测覆盖8/9个full-clean槽，缺王羲之/行；任何按书家汇总都要注明遗漏。宋徽宗全量eval切片21例（楷9、草12）来自binary专门面板时，不得假定与full-clean合同相同；full-clean本身没有宋徽宗草书槽。

近期S4 eval常用eval_test200固定顺序和噪声、EMA、Heun 50步（NFE100）、CFG=1。早期实验存在GPU/CPU、SSIM窗、VAE、采样或CSV版本差异；需按各run身份文件判定，不能只看摘要名称。

2026-11 binary S4的固定test200与full-clean时期的eval200相异，且其二值模型覆盖15槽（含宋徽宗草书），full-clean仅9槽（不含宋徽宗草书）。binary面板评估200字，其中181字曾在训练全集出现，19字全局未见；训练/test图像ID互斥不是作品来源隔离。不要把两组同名“test200/eval200”的分数跨数据合同直接排名。Binary面板精确分层见[数据/模型追加审计](../evidence/data_models_followup.md)和[2026-11 binary结果](results.md#2026-11-top8-binary-s4与flux后训练独立于full-clean)。

## 图像指标及易错点

| 指标 | 实际定义/报告要求 | 解释边界 |
|---|---|---|
| SSIM | 主实现为11×11 Gaussian，sigma=1.5；部分poster/旧ablation使用7×7 uniform box。须记录窗和实现。 | 白背景占比大时，能压过字形局部错误；不代表字正确或审美好。 |
| LPIPS | 报告backbone、版本、预处理和值域。近期Top8记录使用固定评测实现。 | 感知特征距离不是书家忠实度或艺术家评审。 |
| Ink-IoU | 灰度均值<0.5构成整块墨迹mask后计算IoU。 | 对线宽、位置和阈值敏感；不是容差骨架度量。 |
| Ink-SSIM | 墨迹联合bbox裁切，`metrics_ink.py`当前调用`metrics.py` box window，默认尺寸11。 | 与全图Gaussian SSIM不等价；裁切和边界也改变统计。 |
| skeleton IoU | 对阈值mask骨架化后比较交集/并集。 | 对小位移敏感；不能与带距离容差的skeleton F1换算。 |
| 容差骨架F1 | 距离容差内匹配骨架精确率/召回率，依容差像素和代码版本。 | Top10矩阵的该字段不能直接并入Top8 `skel_iou`。 |
| Frag / component ratio | 每图8邻域墨迹连通分量数比`pred/GT`，逐图比值后平均。 | 比值下降不单调表示断笔改善；漏掉整笔或错误粘连也能让它下降。须与墨量、定位和图像案例同看。 |
| soft ink ratio | Top8 `src/eval/in_mem_eval.py`计算逐图`mean(1-gray_pred)/max(mean(1-gray_GT),1e-6)`后平均；near-blank为该ratio<0.10。其他专用CV脚本曾以墨量比<0.01作blank标记。 | 墨量而非位置/字形指标；near-blank阈值/公式随协议而异，跨报告前确认源码。 |
| OCR / writer AUC | 冻结评测器，报告词表覆盖、GT ceiling、作者/字符聚合、参考库及版本。 | 草书OCR低ceiling；AUC不是人工审美评价，训练池或校准集合会影响结论。 |

## 抽样与不确定性

固定eval200配对bootstrap若以字符为cluster，能避免同字重复项被完全当作独立图像；它仍只估计这个开发面板的字符重抽样波动。它不包含训练seed、数据作品来源、不同字帖扫描或生成随机性的方差。支持分组比较还同时受字形难度/作者构成影响。

同一训练过程不同step不是独立seed。多项指标、多组子集的探索需要报告所有观察到的方向及区间，不能只突出显著项。N=9宋徽宗楷等小切片需展示逐项案例并标明高不确定性；poster例图不是随机总体样本。

## 已核对的协议修正与异常

- Top10早期评测100/187字符面板与Top8 eval200不兼容，且Top10矩阵tolerance skeleton F1与Top8 `skel_iou`定义不同。
- eval200fix早期50k full-clean臂在GPU评测、后续点在CPU；结果JSON标明这一设备变化。对于同一点协议可做诊断；跨50k臂的微小差异不能忽略设备差异。
- 2026-12-03/05某4090 posttrain队列存在导入错误 `ModuleNotFoundError: No module named 'src'`；若没有每个evaluation的`complete.json`、身份匹配及逐行CSV，配置/排队/请求标记均不能记为完成评测。后续真实评测须确认checkpoint、行序、设备和完整标记。官方eval wrapper请求identity填`device=3090_gpu`后才查询当前GPU名称，也会接受3090或4090；若使用该路径，必须以运行日志/实测名称修正设备元数据，不能信任该硬编码字符串。
- 2026-12-05的pair110在复用eval200上显示整体多个像素/感知读数改善，但无独立测试、第二seed；宋徽宗专门Poster并未同步普遍改善。不可把整体均值推广为宋徽宗或全书法质量提升。
- GT极性是指标解释的一部分，而不是每个输出的另一个质量结果。冻结敏感性复核发现`img204638`（欧阳询/楷/乘）为黑底白字；只翻转这一行时官方control Ink-IoU `.0591→.3536`、alpha2 `.0697→.3878`。原始GT、训练图及官方CSV保持不变；该sidecar不设全局反色规则。raw IoU低值不能单独称“近空”。逐行来源和侧写见[2026-12-03极性/字面审计](../../../docs/122/07_POLARITY_AND_CLEANING_AUDIT_20261203.md)。
- 144-row OCR/label pilot是CPU triage，不是质量分类器或随机误差估计：它排除草书，覆盖八个非草书训练槽，并特意富集低墨行。目标灰度视图105 literal一致、18不一致、21低置信；低墨富集14例0个高置信匹配。旧次级OCR使用OpenCC T2S会把“託/托、務/务”归一，因此normalized agreement不能替代literal Unicode agreement。身份和阶段路径见[报告](../../../docs/122/07_POLARITY_AND_CLEANING_AUDIT_20261203.md)。

## 源码及协议追踪

- 主图像指标：[metrics.py](../../../src/eval/metrics.py)、[metrics_ink.py](../../../src/eval/metrics_ink.py)。
- Top8评估身份校验与采样设置：[posttrain eval wrapper](../../../tools/posttrain_1203/evaluate.py)、[U-Net evaluation IO](../../../src/unet/io.py)。
- 固定面板、支持数与cluster bootstrap：[evidence.json](../../../docs/1201/evidence.json)、[support pilot results](../../../docs/1201/support_sampling_pilot_results_20261202.json)。
- 完整评测证据目录：[data/evaluation audit evidence](../evidence/data_evaluation_audit.md)。
