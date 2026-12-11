# C2 三分支评判器

C2 直接读取 Sprint 1 geometry cache，不构建全量 `torch.save` 数据包。训练入口接收 JSON 配置：

```json
{
  "metadata": "runs/kg_s4_agile/cache/metadata.json",
  "output": "runs/kg_s4_agile/critic",
  "batch_size": 64,
  "epochs": 25,
  "patience": 5,
  "device": "cuda"
}
```

```powershell
python -m tools.c2_critic.train --config runs/kg_s4_agile/critic.json
```

加载器读取 `metadata.json`、`manifest.parquet`、`valid_bitmap.npy`、
`completed_bitmap.npy`、目标与 STD 两份 int8 memmap、`attrs.f32.npy` 和原始图片。
manifest 必须有 `row_id/image_path/writer_slot/script_slot/character_id/source_group/`
`source_group_id/split` 字段，并提供严格不重叠的 train/val source group。连续类别编号来自
`writer_slot/script_slot`，原始 `writer_id/script_id` 只用于保留身份。数据按
`x=(q-zero_point)*scale` 反量化。图像使用白底 1、黑墨 0 灰度，不用几何缓存的 I 通道替代。

训练为 CUDA-only、BF16 autocast、channels-last、fused AdamW，每轮验证并按验证总损失早停，
最多 25 轮。`latest.pt` 与 `best.pt` 通过临时文件原子替换，包含模型和优化器状态；配置中的
`resume` 指向检查点即可续训。最低验证记录包含三分支的槽内分类损失、槽准确率、属性 Huber，
以及当前验证批次内同字同书体异书家的 2AFC 及配对数。此 2AFC 仅为开发指标，批内配对不够时
会记录 NaN/0 对，不会作为最终准入条件。

以下验收尚未实现，`results.json` 会固定记录 `accepted_for_generator: false`：怀素专属原型损失、
独立 2AFC 复核和冻结 `E_B` 特征的字符分类探针。因此，即使验证损失和准确率良好，也不能把
该检查点宣称为通过 C2 放行。

三个分支分别为：

- `G` 结体：共享编码器提取目标软骨架和对应 STD 软骨架，只将
  `[f_tgt - f_std, f_tgt * f_std]` 送入头部，没有特征旁路。
- `T` 笔势：输入 `[S, U_tilde, V_tilde]` 多尺度方向 CNN。
- `B` 笔法：从四个主方向桶与四个高曲率位置动态裁八个局部 patch，无序 `mean + std` 池化。
