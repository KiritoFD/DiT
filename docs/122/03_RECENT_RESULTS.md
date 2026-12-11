# 近期结果与诊断（历史快照截至2026-12-04）

当前服务、GPU和队列状态以部署文档/实时实测为准；此处不把历史PID或资源快照当作当前事实。规范总结见[实验结果](../method/research/results.md)、[数据](../method/data.md)及[评测协议](../method/research/evaluation.md)。保留以下近期轨迹、pilot数值和fixed16诊断，作为日期报告的紧凑复核页。

## full-clean训练轨迹

固定eval200图像顺序/noise、EMA、Heun50、CFG1；50k评测GPU，后续点CPU。面板用于迭代，不是独立测试。训练数据曝光、LR及采样改变，因此轨迹不等于单变量步数对照。

| 检查点 | SSIM | LPIPS | Ink-IoU | Skeleton-IoU | 组件数比 | soft-ink ratio |
|---|---:|---:|---:|---:|---:|---:|
| V5 resume@60,672 | .521106 | .430369 | .271784 | .017088 | 1.172011 | .984092 |
| pure-clean scratch@50k | .516566 | .439801 | .242628 | .015558 | 1.669876 | .961848 |
| full-clean scratch@50k | .517949 | .439368 | .248752 | .016143 | 2.163537 | .922216 |
| full-clean@80k | .525537 | .432075 | .252961 | .017139 | 1.897350 | .903583 |
| full-clean@85k | .526332 | .430927 | .251756 | .017009 | 1.988332 | .895598 |
| full-clean@90k | .527084 | .429843 | .254330 | .016770 | 2.175852 | .899567 |
| full-clean@100k | .525012 | .431393 | .254147 | .016890 | 2.082737 | .905289 |

pure-clean@50k→full-clean@50k配对差：SSIM +.001377 [−.004599,+.007626]；LPIPS −.000434 [−.005843,+.004865]；Ink-IoU +.006124 [−.004329,+.016616]；Skeleton-IoU +.000585 [−.000603,+.001801]；组件数比 +.493664 [+.135031,+.866460]。图像指标区间多跨0，组件比恶化；数据组成和评测设备同时改变。full-clean同run@50k→80k时SSIM +.007599 [+.002718,+.012617]、LPIPS −.007293 [−.011176,−.003351]；LR phase和采样配比也改变。100k正文使用CPU `complete.json`；summary尾数略有不同。

逐点身份和源表见[1201报告](../1201/RESEARCH_REPORT.md)、[evidence.json](../1201/evidence.json)及[Data.md](../../Data.md)。

## full-clean sqrt-support pilot

3090从同一full-state@100k分叉，旧逐图加权control对槽内`P(cell)∝sqrt(n)`处理，各3k至103k。九槽总质量固定，seed90、batch512/micro256、optimizer/RNG/EMA及restart匹配。parent/control/treatment同eval200 CSV顺序与noise、EMA、Heun50、CFG1、batch16；5000次字符簇bootstrap只针对复用开发面板，不含seed方差。

| 指标 | parent@100k | control@103k | sqrt@103k | sqrt−control；95% CI |
|---|---:|---:|---:|---:|
| SSIM | .525011 | .526261 | .526781 | +.000519 [−.001258,+.002336] |
| LPIPS | .431392 | .429893 | .430106 | +.000212 [−.001331,+.001816] |
| Ink-IoU | .254147 | .256008 | .255246 | −.000762 [−.005500,+.003603] |
| Skeleton-IoU | .016890 | .017312 | .017262 | −.000050 [−.000717,+.000593] |
| 组件数比（≈1参考） | 2.082734 | 1.940483 | 2.047624 | +.107141 [−.107988,+.341948] |
| soft-ink ratio（≈1参考） | .905289 | .906337 | .905134 | −.001203 [−.013981,+.010823] |

处理使singleton格期望抽样share约9.0%→18.33%，但六项总体差区间全跨零；不证明优势或等效。零/低/高支持为80/61/59。完整样本合同及结果见[pilot报告](../1201/SUPPORT_SAMPLING_PILOT.md)和[原始JSON](../1201/support_sampling_pilot_results_20261202.json)。

## fixed16梯度投影诊断

3090 FP32/TF32-off，16条固定训练样本，不存checkpoint且与eval200/fixed28无交集。投影将`pred_xstart`潜空间梯度余弦压至机器零（最大绝对值约`1.2e−7`），但经过U-Net Jacobian后不等于参数梯度解耦或零墨量漂移：`t∈[0.3,0.7]`中段`Δsoft-ink +4.45e−5`，比未正交`+4.80e−4`低>10×，`Δtol2 skeleton +4.06e−4`；低/高噪区仍有漂移（高噪`+1.91e−3`）。这是16样本虚拟更新的机制诊断，不是训练收益或泛化证据。

原始[spec](../../assets/posttrain_1203/decoder_gradient_fixed16/spec.json)、[baseline JSON](../../assets/posttrain_1203/decoder_gradient_fixed16/result.json)和[正交 JSON](../../assets/posttrain_1203/decoder_gradient_fixed16/result_ortho.json)保留逐项结果。该有限诊断不支持“直接把低噪区间作为Mass-Ortho成功窗口”；还需独立训练检验。

## 难字和质量审计

`乘/img204638`原始GT黑底白字，官方IoU低值不能解释为近空；单行反极性sidecar只作敏感性审计。`冠/img404903`也没有被alpha处理修复。alpha2、alpha.5完整配对协议和核心数值分别见[06](06_FOREGROUND_FM_RESULTS_20261203.md)、[08](08_FOREGROUND_ALPHA05_RESULTS_20261203.md)，均`accepted_model=false`。full-clean质量旗标、样本限制与“坏图总数未知”见[09](09_DATA_QUALITY_AND_CLEANING_20261204.md)。
