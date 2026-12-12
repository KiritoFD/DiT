# 书法先验与原图生成实验

2026 年 12 月 12 日，RTX 3090，单种子 90。

**本轮生成实验用原扫描、确定性二值化和按字形修订的标签，从头训练 S4。** 原有 S4 保留书体、标准字形和局部书家调制。暂时不把骨架回归或书家判别器加进生成损失。[训练记录](binary/training.md) 给出实际步数、检查点和进程位置。

| 要回答的问题 | 结论与证据 |
|---|---|
| [模型已经注入了什么先验](priors.md) | S4 用规范字形提供布局，局部书家条件改变笔画写法。包络损失和同字异家速度差只在特定续训组使用。C2、Wave2、Fsoft、Field-FM 各自检验不同假设。 |
| [几何先验能否帮助辨识书家](experiments.md) | 行书三帖留出，墨迹加属性回归得到 76.70%，加几何通道后为 76.56%。五通道没有稳定增益。扣除同字共性，属性原型从 61.74% 提高到 72.25%。 |
| [能否不用 OCR 找到混在一起的写法](glyphs/README.md) | 用墨迹空间分布可分开楷书“一”和“壹”，对近形字不稳定。单横在 Flux 清洗后存在变成多笔结构的实例。 |
| [如何处理原图和修订标签](binary/README.md) | 124,486 张原扫描全部经二值化，逐行修订 250 张的字面与字符 ID。图像、书家和书体保持配对。 |
| [RAW/Flux 字形与 STD 复核](flux_cleaning.md) | 全量双视图结构检索只能筛查异常。20 例人工对账显示，全字库最近邻会产生跨字误报，简繁错配必须先处理。 |
| [下一步如何判断生成是否变好](binary/training.md) | 固定噪声、字和书家，先查少笔字、简繁混写、飞白和断笔，再比较同字跨书家的差异。 |

## 实验次序

[最初的计划](plan.md) 把几何输入和属性损失分开。在行书复验和生成图诊断之后，先比较原扫描灰度与 Flux 图，再决定生成训练的数据。最终方案只用原图。判别器用整帖留出，生成器用全量训练表，两者的评测边界不同。新生成器同时改变目标与部分标签，后续和旧模型比较只能评价总体效果。

## 复算入口

从 3090 仓库根目录执行。下列命令对应早期诊断，使用独立空输出目录重建。生成器的重建命令见[原图实验](binary/README.md)。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
P=/root/miniconda3/envs/s4_cpu_eval/bin/python
G=runs/kg_s4_agile/infra/venv/bin/python
for name in extract audit panels; do
    "$P" -Bu -m tools.pred_bias.glyph.$name
done
for name in xing source mixed; do
    "$G" -Bu tools/pred_bias/train/train.py --config tools/pred_bias/train/$name.json
    "$G" -Bu -m tools.pred_bias.evaluate --run runs/pred_bias_1212/$name
done
for name in parent100 pair110; do
    ../DiT-serving-S4/venv/bin/python -Bu tools/pred_bias/domain/sample.py --arm "$name"
done
"$G" -Bu -m tools.pred_bias.domain.measure
"$G" -Bu -m tools.pred_bias.domain.delta
```

训练表、逐图向量、潜变量、模型和完整日志留在 3090 的 `runs/pred_bias_1212/`。本目录只收录复核所需的小表、图板和统计。

[原扫描降噪、质量分组与简繁数字筛查](variants/README.md)

[clean7 七家楷行训练集与抽样](clean7/README.md)
