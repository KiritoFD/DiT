# C2 三分支评判器

这是 Sprint 2 的最小可运行实现，尚未包含真实数据训练结果。`C2Critic` 的三个分支是：

- `G`，结体。输入软骨架与 STD 软骨架，并且分类头只接收
  `[f_tgt - f_std, f_tgt * f_std]`，没有目标特征或 STD 特征的旁路。
- `T`，笔势。输入 `[S, U_tilde, V_tilde]`，使用多尺度卷积池化。
- `B`，笔法。根据四个方向桶和四个高曲率位置裁出八个局部 patch，使用无序
  `mean + std` 池化，因此头部不接收绝对 patch 坐标。

训练输入是 Sprint 1 产出的 `torch.save` 字典，字段和形状如下：

| 字段 | 形状 | 说明 |
| --- | --- | --- |
| `geom` | `[N,5,128,128]` `int8` | `[I,S,U_tilde,V_tilde,D]`，memmap 原始量化值 |
| `std_geom` | `[N,5,128,128]` `int8` | 同一字形对应的 STD 场 |
| `image` | `[N,1,256,256]` | 原始灰度图，训练前统一到 `float32` |
| `writer_id` | `[N]` | 连续槽位编号 |
| `script_id` | `[N]` | 连续书体编号 |
| `character_id` | `[N]` | 稳定字形编号，用于槽内难负配对 |
| `source_group_id` | `[N]` | 作品/来源组编号，禁止跨组泄漏 |
| `attrs` | `[N,24]` | 24 维 `G/T/B` 属性 |
| `slot_mask` | `[num_scripts,num_slots]` | 每个书体允许参与 CE 的槽位 |

真实训练直接执行：

```powershell
python -m tools.c2_critic.train --data runs/kg_s4_agile/c2_train.pt `
  --output runs/kg_s4_agile/critic/c2.pt --steps 1000 --device cuda
```

启动期会严格检查字段、形状、槽位覆盖和有限非零梯度。`--smoke` 只使用随机张量
验证形状和反向传播，不得作为真实数据训练或 2AFC 验收结果：

```powershell
python -m tools.c2_critic.train --smoke --device cuda
```
