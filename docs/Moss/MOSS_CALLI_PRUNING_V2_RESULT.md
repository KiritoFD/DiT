# MOSS Top8 V2 剪枝实测结果

日期：2026-11-16。执行机器 SSH 96，物理 GPU 1，项目 `/root/Workspace/xy/DiT`。

P0 / P1 / P2 已完成：A（权重协同）、B（激活协同）、C（任务监督掩码）均从未修改的原始 W0 直接切成 30 层、896 hidden、7 个完整 128D heads、2432 FFN。每个候选为 image-only dense 主干，不含 VAE 或正式 S4 条件。

| 候选 | 参数 | BF16 最大绝对误差 | FP32 最大绝对误差 | FP64 最大绝对误差 |
|---|---:|---:|---:|---:|
| A | 300,210,688 | 0 | 0 | 0 |
| B | 300,210,688 | 0 | 0 | 0 |
| C | 300,210,688 | 0 | 0 | 0 |

检查覆盖 t=0.05/0.5/0.95，RoPE、residual RMSNorm、时间 embedding 两层、六组 block modulation、完整 head、成对 FFN、删除 block identity、最终 Norm/调制/输出头。BF16 必须逐元素一致，FP32 最大绝对误差 <3e-4，FP64 strict atol/rtol=1e-8；本表为实际测量，不隐藏较低精度差异。

## 数据与训练事实

- 当前 Top8 CSV 实读16,228行、8位书家、3个书体；CSV SHA256 `b06718964c3edfef0fac16a8026e40915f54ac5e61910b093a726cb46a968d45`。旧 summary/spec 的16,428行记录不作为本次输入证据。
- 排除既有评价图像、按像素去重后15,407张；从中分层取4096 prune_train、1024 prune_valid。后者不参与校准或掩码训练；选中图像使用冻结 FLUX.2 VAE 重新编码、2x2 pack与128通道 BN 归一化。
- B 使用192个 prune_train 样本，分低/中/高噪声聚合；逐 head 的投影后贡献 RMS、逐 FFN neuron 的 down-projected 贡献及激活波动均有记录。
- 最终 C 恰好640次有效更新：128步 Bridge预热+512步掩码优化；effective batch=8，microbatch=8，固定seed20261116。
- 结构 logits 348,186个，临时 Bridge 430,528个参数；原始4,843,153,920个主干参数始终冻结，无任何原参数梯度或优化器状态。
- P1峰值 allocated 10.941 GiB、reserved 12.102 GiB；有效更新平均0.912秒。高精度验收临时使用更多显存，不属于该P1峰值统计。
- C的临时Bridge在导出时丢弃；A/B/C的checkpoint均无TE、Text Adapter、LoRA、Glyph Bridge或运行时mask。
- 各候选312个源张量及312个切片张量均已逐个核对SHA256；原始source文件前后SHA256完全相同。代码快照与代码哈希匹配。

## 必须保留的实现与实验说明

初次零填充掩码图虽通过FP64数学等价检查，却出现BF16相对误差最高约64%，故拒绝其数值验收并中止首轮C。该轮完成244次更新，保留在 `rejected_zero_filled/`，未继承到最终C。

最终硬前向从只读W0提取所选子矩阵，以与dense候选相同的GEMM形状执行；反向使用完整冻结掩码图的output STE，属于有偏梯度代理。最终C从零重跑128+512步；上表是修正后的验收，BF16差异为零。

## 产物与下一阶段

产物根目录：`/root/Workspace/xy/DiT/assets/moss_prune_v2_20261116`。

- `A/dense.pt`、`B/dense.pt`、`C/dense.pt`：各约573 MiB的BF16 dense主干。
- 各候选目录的 `indices.json`、`inheritance.json`、`equivalence.json`：完整L/I/H/J、逐张量继承证明及数值验收。
- `mask_training.jsonl`、`final_mask_logits.pt`、`mask_resume.pt`：最终640步日志、logits及可恢复优化器/RNG状态；Bridge仅存在于研究断点，不进入dense模型。
- `AUDIT.json`、`source_files_before.json`、`source_files_after.json`、`code_manifest.json`、`executed_code/`：源文件、输入、代码与产物哈希证明。
- `index_comparison.json`：结构索引交集；只描述结构选择差异，不代表质量排序。

**P3尚未执行，尚未选定主线，也未启动正式50k训练。** 按原方案，下一阶段需对A/B/C在同一Top8数据及正式S4 strong STD/R2/I1/Script配置下各恢复5k，再以独立prune_valid的字形/笔画/书家/感知指标选择模型，恢复所选5k断点续至50k。当前Top8 scratch的STD增强off不能替代正式strong STD。

读取image-only候选：

```python
import torch
from tools.moss_calli.prune_v2.graph import ImageOnly
bundle = torch.load('assets/moss_prune_v2_20261116/C/dense.pt', map_location='cpu', weights_only=False)
model = ImageOnly(**bundle['architecture']).bfloat16()
model.load_state_dict(bundle['state_dict'], strict=True)
model = model.cuda().eval()
```

这些是尚未进行S4恢复的剪枝子网络，不能据此宣称文字/书家质量已恢复或C优于A/B。
