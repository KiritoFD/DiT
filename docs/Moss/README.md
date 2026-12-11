# MOSS-Calli: 实验结论与资产索引

## 当前结论

MOSS-Calli 已完成 **P0–P2 的结构选择、300M 权重切片和数值等价验证**，没有完成小模型 S4 恢复训练。A/B/C 是三个未恢复的 image-only 候选；没有主线选择、可部署模型或已验证的书法质量结论。原始 5B 主干保持冻结。后续训练和部署文档中的方案均为未执行计划。

| 阶段 | 实际状态 |
|---|---|
| P0 数据整理与冻结 5B 校准 | 完成；B 使用192张训练图做低/中/高噪声激活统计 |
| P1 任务监督结构掩码 | 最终 C 完成128步 Bridge 预热+512步掩码优化，共640步 |
| P2 A/B/C 切片及等价核验 | 完成；每个候选300,210,688参数，312个继承张量逐项校验 |
| P3 三候选各5k恢复评价 | **未启动** |
| 选定候选续训至50k | **未启动** |

执行证据：96节点、物理GPU 1，日期2026-11-16。详见[剪枝实测结果](MOSS_CALLI_PRUNING_V2_RESULT.md)及远端产物 `96:/root/Workspace/xy/DiT/assets/moss_prune_v2_20261116/`。索引、继承、等价结果、日志、断点和执行代码快照均位于 A/B/C 产物目录；被拒绝首轮在 `rejected_zero_filled/`，未向最终候选继承。

## 实际实验合同

- 输入 CSV 为 `assets/new8_20261115/train.csv`，SHA256 `b06718964c3edfef0fac16a8026e40915f54ac5e61910b093a726cb46a968d45`；实读16,228行、8位书家、3种书体。像素去重并排除已有评价图后有15,407张；分层得到4,096张 `prune_train` 和1,024张独立 `prune_valid`。
- 原始 MOSS 权重 W0 未更新。P1 反向用于优化新增结构 mask 与临时 Glyph Bridge；5B 主干无梯度、无 LoRA、无 optimizer 状态。导出候选时丢弃 Bridge。
- A/B/C 均从 W0 直接切为30层、896 hidden、7个完整128维 heads、2,432 FFN；不经过1B或691M中间模型。A为协同权重评分，B为激活协同评分，C为任务监督 mask。
- C 最终640步的 effective batch 和 microbatch 均为8，固定seed `20261116`。原始4,843,153,920个主干参数始终冻结；结构 logits 为348,186个标量，临时 Bridge 为430,528个参数。
- 首轮零填充硬掩码检查虽有FP64误差约`1e-11`，BF16相对误差却最高约64%，故拒绝该路径；首轮C在244步中止。最终硬前向改为抽取真实子矩阵，并用有偏 output-STE 代理反向。
- 最终 A/B/C 在`t=0.05/0.5/0.95`的BF16、FP32、FP64验收输出逐元素一致（最大差异0）。验收覆盖RoPE、RMSNorm、时间路径、block调制、Attention/FFN、删除层identity和输出head。每个候选312个源/目标张量哈希配对通过，W0前后SHA不变。
- 最终 C 更新平均0.912秒，峰值allocated 10.941GiB、reserved 12.102GiB；这是P1掩码搜索成本，不是P3吞吐。

这些结果只证明**继承张量和实现的数值等价**，不证明候选的图像质量、字符正确率、书家风格或可恢复性；当前没有候选排序。

## 文件与复现入口

- [V2 实验记录](MOSS_CALLI_PRUNING_V2_RESULT.md)：数据合同、A/B/C指标、失败轮次、继承哈希、验证范围、产物和未启动的下一阶段。
- [资产下载脚本](../../moss_assets.py)：`inspect`、`download`、`verify`；只涵盖MOSS Transformer/VAE等指定文件，不包含训练器。下载需要联网，不能将其描述为已下载或已验证的模型资产。

旧V1 Top10/weight-only训练蓝图和V2未执行的P3/50k扩展提案已从重复长文中移除；其与实际Top8 V2 P0–P2实验的差别及未执行边界已在本页和实验记录中说明。

原始官方来源：[MOSS-Image-Base](https://github.com/OpenMOSS/MOSS-Image)、[SANA 1.5](https://proceedings.mlr.press/v267/xie25b.html)、[TinyFusion](https://openaccess.thecvf.com/content/CVPR2025/html/Fang_TinyFusion_Diffusion_Transformers_Learned_Shallow_CVPR_2025_paper.html)、[OBS-Diff](https://arxiv.org/abs/2510.06751)、[PPCL](https://openaccess.thecvf.com/content/CVPR2026/html/Ma_Pluggable_Pruning_with_Contiguous_Layer_Distillation_for_Diffusion_Transformers_CVPR_2026_paper.html)、[Minitron](https://arxiv.org/abs/2407.14679)、[FLAP](https://ojs.aaai.org/index.php/AAAI/article/view/28960)。这些文献提供方法动机，不是本项目结果证据。
