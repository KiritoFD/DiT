# MOSS-Calli严格S4训练方案（未执行计划索引）

本文件曾记录一次性MOSS剪枝初始化后按S4@50k训练的完整计划。对应的P3恢复训练和50k训练**均未启动**；该文不提供可部署模型或质量结果。V2实测与最终状态见[MOSS-Calli索引](README.md)及[剪枝实测结果](MOSS_CALLI_PRUNING_V2_RESULT.md)。

历史草案与实际V2实验还存在数据协议差异：V1按Top10与weight-only裁剪构想编写；V2实际使用Top8、A/B/C结构剪枝和监督mask，仅完成P0–P2。不得把旧文中的Top10、训练配方或评测计划当作V2已执行内容。
