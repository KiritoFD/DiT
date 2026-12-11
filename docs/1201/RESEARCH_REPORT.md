# Top8/S4 诊断报告：覆盖、条件矩阵与近期试验

> 历史专题快照，主要记录2026-12-01至12-04的Top8 full-clean观察。总体方法与实验结论已提炼至[研究演进](../method/research/history.md)、[数据合同](../method/data.md)、[条件机制](../method/models/conditioning.md)、[实验结果](../method/research/results.md)和[评测协议](../method/research/evaluation.md)。本页只保留可复核的本专题协议和数值；日期快照不代表当前训练或服务状态。

## Top8数据与训练合同

| 训练线 | 数据及起点 | 训练合同/比较边界 |
|---|---|---|
| `S4_top8_clean_v5` | V4迁移后加清洗数据；最终60,672步 | 非scratch，不能与pure/full scratch作单变量比较。 |
| `S4_top8_pure_clean` | 57,170 Klein + 11,214 FLUX，共68,384行 | scratch 50k、均匀行采样；3,693字、12,582格、5,818 singleton。 |
| `S4_top8_flux_full` | 124,486行、4,067字、15,499格 | scratch 50k、均匀行采样；9槽，`pair_fraction=0`。 |
| `S4_top8_flux_full_100k` | full-clean同一图像/latent，自50k续训 | 第二阶段重启LR并按槽位重配比，不是只增加步数的对照；槽权重为怀素草11%、欧阳询楷16%、王羲之楷20%、王羲之行10%、米芾行7%、苏轼行7%、宋徽宗楷11%、颜真卿楷12%、黄庭坚行6%。 |

全体图像数不等于有效字格支持。固定eval200里pure-clean有104个零支持、62个1–4行、34个5行以上目标格；full-clean分别为80、61、59。zero组还混合槽内缺字与未训练Writer×Script槽。两集合的来源组成不同，不能将差值只归因于样本数量。

## 固定面板的近期指标

各点用EMA、Heun50/NFE100、CFG=1和同一`eval_test200.csv`顺序/派生噪声；按汉字簇做5,000次配对bootstrap。full 50k在GPU评估，后续点在CPU评估。此eval200曾用于实验判断，不是独立最终测试。

| 检查点 | 步数/设备 | SSIM ↑ | LPIPS ↓ | Ink-IoU ↑ | skeleton-IoU | 连通组件数比（约1参考） | soft-ink ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| V5 | 60,672 | .52111 | .43037 | .27178 | .01709 | 1.172 | .98409 |
| pure-clean | scratch 50k / CPU | .51657 | .43980 | .24263 | .01556 | 1.66988 | .96185 |
| full-clean | scratch 50k / GPU | .51795 | .43937 | .24875 | .01614 | 2.16354 | .92222 |
| full-clean | 80k / CPU | .52554 | .43207 | .25296 | .01714 | 1.89735 | .90358 |
| full-clean | 85k / CPU | .52633 | .43093 | .25176 | .01701 | 1.98833 | .89560 |

full50k−pure50k配对差：SSIM `+.00138 [−.00460,+.00763]`、LPIPS `−.00043 [−.00584,+.00487]`、Ink-IoU `+.00612 [−.00433,+.01662]`、skeleton-IoU `+.00059 [−.00060,+.00180]`，区间均跨零；连通组件数比差`+.49366 [+.13503,+.86646]`。数据组成、来源和GPU/CPU评测同时变化，因此不能将此差异断定为清洗或数据规模的因果效果。组件数比也不能单独判定断笔或粘连。

同一full-clean续训50k→80k：SSIM `+.00760 [+.00272,+.01262]`、LPIPS改善`.00729 [.00335,.01118]`；Ink-IoU `+.00421 [−.00422,+.01237]`、skeleton-IoU `+.00100 [−.00016,+.00217]`、组件数比差`−.26619 [−.63359,+.05722]`。训练同时改变LR阶段和槽位配比，故只支持该联合续训方案在此面板上的均值变化。

full-clean@80k按目标格支持分层的Ink-IoU为：零支持`.171 (n=80)`、1–4行`.289 (n=61)`、5行以上`.327 (n=59)`。这是与字符难度混杂的关联，不是支持数量的因果效应。配置推算“乘”在100k期望曝光约5,171次（前50k约2,468，后50k约2,703）；这是有放回抽样期望，不是实际逐行计数或独立写法数量。

## 难字观察与GT极性勘误

`img204638`为欧阳询楷“乘”，GT是黑底白字。官方raw Ink-IoU control `.0591`、alpha2 `.0697`；冻结sidecar仅反转此行后为`.3536`、`.3878`，所以旧数值不能称生成近空，也不定义全局反色或改动正式评测。各checkpoint的旧raw SSIM/IoU点值和GT状态见[原始极性审计](../122/07_POLARITY_AND_CLEANING_AUDIT_20261203.md)。

`img404903`欧阳询楷“冠”在full/V5有46行精确格支持、68k pure-clean中仅2行；覆盖变化重要但不证明46行足够。难字归因先核CSV/Unicode、Writer/STD、latent/VAE映射，再固定同一`z_t`检查条件反事实，详见[评测协议](../method/research/evaluation.md)和[诊断目标](../method/research/objectives.md)。

## Top10 S0/S1/S4矩阵参考

这组历史矩阵是4090、同Top10数据、scratch 50k、val100；Strong STD、`pair_fraction=.30`、batch512、约115.7M参数。它与Top8 full-clean合同不同。

| Arm | Writer表征→注入 | SSIM ↑ | LPIPS ↓ | Ink-IoU ↑ | 组件数比 | 宽度/GT | tol2骨架F1 ↑ | 旧E-G AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| S0 | 向量→Global AdaGN | **.6027** | **.3395** | .2859 | 2.627 | 1.144 | .192 | 82.13% |
| S1 | 向量→Spatial AdaGN | .5866 | .3494 | .2806 | **2.265** | **1.234** | .179 | 83.50% |
| S4 | Writer×STD LocalCNN→Spatial AdaGN | .5988 | .3405 | **.2951** | 2.299 | 1.196 | **.196** | 84.91% |
| S5 | 局部Attention→Cross-Attention | .5975 | .3425 | .2851 | 2.385 | 1.175 | .190 | **87.98%** |

S4−S0的SSIM配对差`−.0040 [−.0112,+.0035]`跨零；Ink-IoU差约`+.0093`、tol2 F1 `.192→.196`。S0的SSIM/LPIPS点值较好，S4的Ink-IoU/tol2骨架F1点值较好。S0→S1仅更换注入，SSIM差`−.0162 [−.0262,−.0076]`，且S1笔宽增大；组件数比下降不能解释为拓扑改善。S1→S4替换局部表征后折中恢复，但不能拆成Spatial AdaGN单独收益。精确矩阵定义、其余臂结果与来源见[条件机制](../method/models/conditioning.md)和[UNet结果](../method/models/unet.md)。

S4后续E-G AUC重算为85.89%，S0为83.86%；另一个E-L评价器反向排序（S4 72.27%、S0 73.71%）。早期100字Writer prototype Top-1为S4 62%、S0 63%、S5 63%，真迹ceiling86%。这些都只表明冻结评价器能读出部分身份信息，不等价于真实笔法或跨来源因果风格。

## 字格支持度采样pilot（3090）

单seed、matched 3k：control为旧逐图CSV权重；treatment固定Writer×Script槽总质量、槽内按`P(cell)∝sqrt(n_cell)`抽样。两臂从同一100k checkpoint及optimizer/RNG/LR restart分叉至103k，3090串行训练、CPU评测；三组固定面板`img_id`一致，n=200。首次评测因训练环境缺`torchvision`失败，后用`s4_cpu_eval`重跑。两臂均正常结束。以下为treatment−control与汉字簇bootstrap 95% CI（5,000次、192簇）：

| 指标 | Control | sqrt | 差值与95% CI |
|---|---:|---:|---|
| SSIM ↑ | .526261 | .526781 | +.000519 [−.001258,+.002336] |
| LPIPS ↓ | .429893 | .430106 | +.000212 [−.001331,+.001816] |
| Ink-IoU ↑ | .256008 | .255246 | −.000762 [−.005500,+.003603] |
| skeleton-IoU | .017312 | .017262 | −.000050 [−.000717,+.000593] |
| 组件数比（约1参考） | 1.940483 | 2.047624 | +.107141 [−.107988,+.341948] |
| soft-ink ratio | .906337 | .905134 | −.001203 [−.013981,+.010823] |

六项区间均跨零；该pilot没有证明sqrt方案优于旧采样，也不证明两者等效。分组点差仅作描述：zero n=80的Ink-IoU/骨架IoU/组件数比差`+.00237/+.00074/+.107`；low support n=61为`−.00412/−.00091/+.141`；high support n=59 Ink-IoU差`−.00154`、组件数比差`+.072`。无组内CI、多重比较校正或独立测试。不要据此扩训。

完整机器快照为[结果JSON](support_sampling_pilot_results_20261202.json)，SHA256 `9df60a568fb4a0191022e8cf9ac4feecff33a8dc9fed8a636ce03b7406f8633e`，与3090汇总相同；逐样本CSV保留于3090 `assets/flux-full/support_ab/eval_{100k,control_103k,sqrt_103k}/eval_stdskel_batch.csv`。短索引见[SUPPORT_SAMPLING_PILOT.md](SUPPORT_SAMPLING_PILOT.md)。

## 证据入口

- [方法与主题历史](../method/README.md)、[Top8数据合同](../method/data.md)、[条件机制](../method/models/conditioning.md)、[实验结果](../method/research/results.md)、[评测协议](../method/research/evaluation.md)。

- [S矩阵原始汇总](../1028/metrics/S_full.md)、[Writer指标](../1028/metrics/writer.md)、[canonical条件/配方依据](../method/models/conditioning.md)及[binary S4结果边界](../method/research/results.md)。

- [固定面板与pilot身份](evidence.json)、[GT极性审计](../122/07_POLARITY_AND_CLEANING_AUDIT_20261203.md)、[在线模型身份](../deployment/models.md)。

- 本目录[索引页](README.md)不代表现行服务状态。
