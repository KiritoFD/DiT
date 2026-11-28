"""MOSS-Calli：无文本 MOSS Transformer 书法生成模型。

权重谱系：MOSS-Image-Base -> P0 LoRA 适配 -> P1/P2/P3 结构化剪枝 -> P4 S4 专项。
本包只含模型与条件/权重契约；训练入口在 tools/moss_calli/。
"""
