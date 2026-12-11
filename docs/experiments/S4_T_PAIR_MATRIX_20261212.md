# T 分支全验证集同字异家评测，指标审计更正，2026-12-12

使用真实 v2 结构场 cache 与 C2 best checkpoint（训练 step 1,773，6 epochs 内最低验证损失 1.12063），验证 split 中 active 楷/行书和训练已见作者槽共 8,564 行、1,354 个 (script, character) 组。

## 正确的跨样本 2AFC

以一位作者 A、一位作者 B 在同字同体的验证图像为一对，真正的 pairwise 2AFC 是：A 图上 `score(A)>score(B)`，以及 B 图上 `score(B)>score(A)`，两个方向各算一个判决。用远端 `tools/c2_critic/evaluate_pairs.py` 的保存输出 `critic_structure_v2/pair_eval_full.json` 计算：

- T 总体准确率 **53.21% / 46,444 个有序跨图判决**。
- 楷书 **51.99% / 41,854**；行书 **64.31% / 4,590**。
- 对照：G 总体69.74%，B总体52.04%。这些仍是复用验证图片的开发评估，不是独立统计样本，也不是生成器准入。

`pair_eval_full.json` 每个书体总计中按验证图片 cartesian 配对，图片/作者方向的计数可能不平衡。Wave 1 原定“1000+ 对、按书体和作者两两拆分”已满足判决量，但完整pairwise作者对矩阵不在该输出内；需在正确公式下再汇总才能做writer-pair判断。

## 撤回的指标

此前文档/脚本报告的 T=`74.53%`（楷79.11%、行61.41%、6,499判决）**不是2AFC，全部撤回**。脚本 `runs/kg_s4_agile/infra/evaluate_T_pairs.py` 错把同一张图的“目标writer logit > rival logit”当成pairwise判决，因此测到的是同图 one-vs-rival slot-margin 分类准确率；并且每个字每家只取一条代表样本，导致决策数少于全配对评估。不能将它与 `evaluate_pairs.py` 的跨图公式混称2AFC。

正确性核对以保存的 checkpoint step、validation row count、slot filter 和公式为依据。`evaluate_pairs.py` 的跨图比较是当前可用的 2AFC 点估计。真正 pairwise 结果依然有验证行重复、楷/行分布不平衡和仅单一训练 seed等边界，C2继续 `accepted_for_generator=false`。