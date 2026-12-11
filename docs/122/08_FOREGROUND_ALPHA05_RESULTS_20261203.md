# Foreground-weight dose pilot α=0.5 · 2026-12-03

## 合同与判定

3090单seed matched续训：full-state`flux-full@100k`同父点，各续3,000步至103k；只把target occupancy权重定为`normalize_mean(1 + 0.5 × occupancy)`。其余数据、seed90、batch512/micro256、optimizer/RNG/EMA/restart相同。parent/control/treatment共享eval200样本与noise、EMA、Heun50、CFG1和batch16；5,000次字符簇bootstrap仅针对复用开发面板。

| 指标 | α=.5−control | 95%字符簇CI |
|---|---:|---:|
| SSIM | −.01269 | [−.01525,−.01024] |
| LPIPS | +.00523 | [+.00320,+.00728] |
| Ink-IoU | +.02092 | [+.01605,+.02616] |
| strict skeleton-IoU | +.000716 | [+.000038,+.001400] |
| soft-ink ratio | .89822→1.04320 | Δ +.14498 [+.12511,+.16552] |
| tolerance skeleton F1 | tol2 +.00359; tol4 +.00740 | tol2 CI跨0；tol4[+.00142,+.01362] |

结论为`inconclusive / accepted_model=false`：LPIPS超过+.005伤害margin、SSIM退化；ink overlap与部分结构读数提升但没有通过接受门。它比alpha2少增墨，仍不是断笔修复证据或新默认。不能把复用eval200的区间解释成seed稳健性。

`乘/img204638`存在反极性，raw单图Ink-IoU不能推出近空；`冠/img404903`亦未修复。固定21项poster标注、旧OCR归一和逐图明细见保留的[07极性审计](07_POLARITY_AND_CLEANING_AUDIT_20261203.md)。

完整对比JSON、completion/checkpoint身份审计、CSV、逐图tolerant skeleton JSON及poster/row map均保留于`assets/posttrain_1203/`和3090 `assets/flux-full/posttrain_1203/`；原始endpoint SHA为`59ed20ca8906bf1f4790e054af6f8001293d2d8dac177f1eb9ed7dca73a93859`。当前规范总结见[results](../method/research/results.md)与[训练目标边界](../method/research/objectives.md)。
