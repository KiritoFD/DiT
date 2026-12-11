# 方法图像索引

以下图像是按固定画布并列展示的原样样本，不裁切、配准、阈值化或修饰图像像素。Poster仅说明特定面板，不是随机总体样本，也不构成独立审美评测。图录的范围和来源见[`catalog.json`](catalog.json)。

| 图 | 人口/协议 | 解释边界与身份 |
|---|---|---|
| ![Huizong Kai clean57k comparison](huizong/clean57k_huizong_kai9_pair110_1125_115k.png) | 宋徽宗楷9，eval200fix indices95–103；GT、pair110、clean57k112.5k、115k。 | 复用开发面板子集；不是独立测试。逐图身份见[provenance](huizong/clean57k_huizong_kai9_pair110_1125_115k.json)。 |
| ![Huizong cursive clean57k comparison](huizong/clean57k_huizong_cursive12_pair110_1125_115k.png) | 宋徽宗草书12，indices104–111及178–181。 | full-clean没有宋徽宗草书训练槽；是域外诊断，不得与楷书汇总。来源见[provenance](huizong/clean57k_huizong_cursive12_pair110_1125_115k.json)。 |
| [Matrix64 S0](matrix64/S0_poster.png) / [S4](matrix64/S4_poster.png) | Top10单seed、50k、val100。 | 结构/条件机制筛选；配对区间大多跨零。像素拷贝来源为[原始poster目录](../../../ANALYSIS/style_repr_injection_matrix_20261026/progress_posters_20261028/)。 |
| [Decoder J0](matrix64/J0_poster.png) / [J2](matrix64/J2_poster.png) | Deep85、heldout187、短程5k。 | 同协议诊断，不是独立测试；Decoder联合目标变化不能单因果归因。 |
| ![Huizong training source audit](huizong/training_9.png) / ![evaluation audit](huizong/eval_9.png) | 训练样本与评测样本的数据问题排查。 | 仅选定诊断例，不代表全量图像；对应原件见[`sharp4_partial`](../../../docs/125/assets/sharp4_partial/)。 |
| ![Qwen topology screen](huizong/Qwen_topology_close_top30.png) | 1,980例中按选择统计排序的Top30。 | 选择展示用于讨论Qwen候选，不是随机评估，也不作为自动修复；原件在[`qwen21_topology_full`](../../../docs/125/assets/qwen21_topology_full/)。 |
| ![Area-match target screen](huizong/area_match_screen10.png) | 十例GT/raw Qwen/形态处理候选对照。 | 这是目标处理筛查图，不是area-match第二轮模型输出；结构合并风险仍存在。 |

**area-match限制：** 第二轮Qwen训练完成115k，三套评测CSV和checkpoint身份在[post-training evidence](../evidence/latest_posttrain_20261206.json)。实际模型输出图未取得（SCP超时），本图册没有该模型的生成样图；不能用clean57k面板代替。
