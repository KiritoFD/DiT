# 2026-11 S4 Binary 历史材料入口

原`docs/1123/S4书法生成阶段报告与复现手册.md`为历史阶段报告，混合了Top8 binary训练、书家专项后训练、test200评测、V1.1边缘代理和Qwen裁判结果，并包含未验证的训练启动命令。去重后的研究结论已迁入规范结果与证据页；旧报告不再作为可执行复现说明。

## 规范结论与证据

- [Binary S4结果、H1/H2、V1.1/CFG及Qwen裁判边界](../method/research/results.md#2026-11-top8-binary-s4与flux后训练独立于full-clean)
- [Top8 binary数据、latent/VAE身份和支持度](../method/evidence/data_models_followup.md)
- [数据和模型证据索引](../method/evidence/data_evaluation_audit.md)
- [书家专项训练合同和P0诊断](WRITER_SPECIALIST_20261117.md)
- [冻结的test200逐项评测和裁判证据](../../assets/remote96_eval_20261121/README.md)
- [Qwen裁判原始报告及票数审计](../../assets/remote96_eval_20261121/five_dimension_eval_1123_final/REPORT.md)

旧报告中的训练命令没有在本次审计中验证；不要从历史命令直接启动训练。模型、数据、环境和评测身份以当前规范合同及其原始manifest为准。
