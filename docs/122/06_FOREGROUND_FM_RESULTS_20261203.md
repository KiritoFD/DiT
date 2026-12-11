# 2026-12-03 · S4 foreground-alpha2 matched continuation

## 合同与判定

3090单seed；control与alpha2从同一`flux-full@100k`完整父点续训至103k，各3,000步。唯一变化是GT occupancy空间权重`normalize_mean(1 + 2 × occupancy)`；seed90、batch512/micro256、optimizer/RNG/EMA及restart相同。两臂及parent在同一eval200固定CSV/noise、EMA、Heun50、CFG1、batch16评估；5,000次字符簇配对bootstrap仅表示此开发面板的不确定性，不含seed/source方差。

| 指标 | alpha2−control | 95%字符簇CI |
|---|---:|---:|
| SSIM | −.03979 | [−.04601,−.03378] |
| LPIPS | +.01709 | [+.01275,+.02141] |
| Ink-IoU | +.04665 | [+.03700,+.05638] |
| strict skeleton-IoU | +.00124 | [+.00032,+.00215] |
| soft-ink ratio | .8982→1.3207 | Δ +.42245 [+.37112,+.47577] |
| tolerance skeleton F1 | tol2 +.00860; tol4 +.01752 | [+.00203,+.01530]; [+.00829,+.02691] |

预设screen判`regressed`、`accepted_model=false`：墨迹IoU和容差骨架提高，但LPIPS超过+.005伤害门，SSIM下降且墨量约高于GT 32%。不得称作断笔修复或新默认。

训练control曾因助手误处理中断于102516，保留安全点；用户恢复后续跑484步正常完成103k。这是事故时间线，不是处理臂训练差异。

`乘/img204638`原GT反极性令raw分数低估；单行sidecar的control IoU .0591→.3536、alpha2 .0697→.3878，未改官方GT/CSV。`冠`支持46亦未修复。完整逐组/单图结果、历史图像与分析见保留原件：`assets/posttrain_1203/current_result_report.json`、`eval_snapshot_final.json`、`analysis_results_full.json`、`poster_foreground_103k.png`及[07极性审计](07_POLARITY_AND_CLEANING_AUDIT_20261203.md)。训练身份/完整报告见[原工具合同](../../tools/posttrain_1203/README.md)与[规范实验结果](../method/research/results.md)。
