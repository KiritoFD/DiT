# OCR与风格可分性：进一步评估

输入复用`assets/flux_writer20k_20261117/all8_test200_20261121/samples`：15个checkpoint×200张，已包含全部8位书家，不重新采样。

## 已完成：历史T2的29维笔画特征

入口`tools/ocr_style_eval/style_cpu.py`，CPU执行，直接复用`tools/probe_style_separability.py`的`feat_style`、`run`，不更改历史特征和分类器。

- 29维特征；严格按字符分组5折，seed0，Ridge λ=.01；旧代码`acc_logreg`实际已是Ridge闭式分类器。
- 所有checkpoint使用同一200条记录、相同分折；GT原灰度及GT二值版均作参考。
- 原历史T2为在生成特征上训练/测试探针的可分性；补充GT训练→生成测试的留字探针，用来区别类别可分和身份一致。这两项不混称同一个指标。
- 基准：二值GT Ridge 24.4589%，原灰度GT Ridge24.9845%；二值GT最近质心23.0194%，其置换参考均值13.6625%。
- 补充固定GT探针对GT自身准确率24.5%，8人宏平均19.3468%；真实怀素0%。此手工探针对当前书家身份的判别力有限，不能作为最终排名裁决。
- 生成样本的T2得分可能高于GT参考值；GT不是数学上限，比值大于1不表示风格优于真迹。

结果`assets/flux_writer20k_20261117/all8_test200_20261121/ocr_style_20261121/{STYLE_REPORT.md,style_results.json,style_summary.csv,gt_calibration.json}`。15组T2完成；OCR及DINO后续已在本地完成，状态见下文。

## 专用单字OCR：已恢复并完成

用户确认目标为历史单字识别器。已从4090恢复读光 ConvNextViT `duguang_ft_ext.pt` 及原字表，沿用 `tools/diag/common.py::ocr_score` 的预处理与时间步选取。此前Paddle/RapidOCR方向错误，已停止，不纳入本轮结果。

本地 `assets/remote96_eval_20261121/local_ocr_duguang`：15×200预测+400 GT全部完成，字表覆盖181/200。原GT Top1 68.51%、二值GT 67.40%；怀素GT Top1仅4.35%，需单列识别器局限。完整各书家Top1/Top5及整体、GT可识别子集见 `OCR_REPORT.md`、`results.json`、`by_writer_top1.csv`、`by_writer_top5.csv`。

## DINO风格探针

旧T2 DINOv2-S/14权重不在96历史位置。`/model`找到VOSR自带DINOv2-B/L，架构不同，不能冒充原S/14重现。应先恢复原S权重；若另用B骨干，必须单列为新协议并对同一GT校准。

DINO的留字CV、GT参考、置换参考应一起报告；可分性本身不能证明作者身份正确，也不能自动证明草法正确。书体分布与书家相关，需检查是否只把楷/行/草分开。

本地更新：原DINOv2-S/14权重已找到，15组本地评测完成，见 `assets/remote96_eval_20261121/local_dino_style/DINO_REPORT.md`；二值GT Ridge34.99%，原GT32.49%。上述96缺权重描述为此前远端检查记录。
