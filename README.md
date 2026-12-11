# Callig-DiT（马良）

面向中文书法的条件图像生成研究项目。项目研究标准字形条件、书家与书体表示、生成器和VAE/Decoder如何影响字形结构、笔墨和泛化。

## 项目路线

研究始于DiT/DDPM及多种字符条件，之后发展到latent Flow Matching、空间字形条件、CNN U-Net和多轮后训练。每一时期使用的数据、VAE latent、模型与评测协议不同，结果必须在各自合同内解释。

当前Top8主线以64×64 STD-soft字形、Writer和Script为条件，在SD-VAE的4×32×32 latent中训练CNN U-Net预测Flow Matching velocity，再由匹配的Decoder生成256×256书法图。早期DiT是相关研究谱系的一部分；现有证据没有完成控制数据、条件、模型规模与训练预算的DiT/U-Net架构胜负比较。

## 数据与当前模型

full-clean训练表有124,486行、9个Writer×Script槽、4,067个训练字符标签和15,499个精确字格，其中5,179格只有一个训练样本。图像行数不能代表独立作品、来源多样性或书法质量；数据版本、字面标签、作品身份与重绘来源需分别核验。

2026-12-09双机部署核验记录显示，4090生产服务与独立3090服务各常驻三份EMA权重，使用stock `sd-vae-ft-ema`：

| Checkpoint | 角色 |
|---|---|
| `full100` | 100k主线回滚基线 |
| `Qwen-area115k` | 面积校准目标的后训练对照 |
| `pair110` | 服务默认开发候选 |

服务默认候选不等于科学上已接受的最佳模型。三者使用相同VAE合同；在线模型身份、SHA与适用边界见[模型表](docs/deployment/models.md)。

## 研究结论与限制

- Top10 matrix64同合同单seed比较中，S4的Ink-IoU和容差骨架F1点估计较高，S0的SSIM和LPIPS较好；多数配对区间跨零，不能称S4全面胜出。
- Top8复用eval200开发面板上，pair110作为当前整体开发参考。它同时改变配对采样与Δv监督，没有独立测试或第二seed，不能拆解单一机制的因果贡献。
- 宋徽宗raw-topology mix50与面积匹配mix50均未在专门楷书9例上全面超过pair110。面积匹配缓解欠墨、改善部分重叠/分量指标，但像素、骨架与结构读数仍有取舍。
- target-derived前景权重提高Ink-IoU时也降低SSIM、恶化LPIPS并增加墨量；Frag下降也可能来自漏笔或错误粘连。
- latent、VAE与Decoder共同决定最终像素。较好的真迹重建分数不能单独证明生成latent拓扑正确；像素指标也不能替代书风盲评或来源留出。

上述结果多来自复用开发面板、单seed和小型书家子集。详细协议、逐臂数值、失败与未启动实验见[结果分析](docs/method/research/results.md)和[实验总账](docs/method/experiment_ledger.csv)。

## 评测原则

近期Top8 eval200是200张图、192个字符的复用开发面板，并非独立来源测试；它还缺少full-clean的王羲之/行书槽。配对bootstrap只描述该面板的字符抽样波动，不包含训练seed或作品来源变化。

SSIM、Ink-IoU、骨架指标、Frag和墨量分别测量不同现象。必须同时报告协议、样本身份和图像案例；单个分数改善不能替代字形审查、书风盲读或独立来源留出。详细定义见[评测方法](docs/method/research/evaluation.md)。

## 研究与维护文档

| 入口 | 内容 |
|---|---|
| [方法知识库](docs/method/README.md) | 数据、DiT/U-Net、条件、VAE、训练目标与结论边界 |
| [实验历史](docs/method/experiments.md) | 运行身份、状态、来源关联和历史结果索引 |
| [日期报告与原始表格](docs/experiments/README.md) | 历史协议报告、原始评测表和逐阶段证据索引 |
| [双机部署手册](docs/deployment/README.md) | 当前模型、API、性能、恢复与公网验收 |
| [资产维护记录](docs/maintenance/README.md) | 4090清理批次、删除清单及保留理由 |
| [全仓文档导航](docs/README.md) | 文档主题入口与历史材料索引 |

## 训练与复现

训练入口依模型家族而异。后期U-Net配置可从仓库根目录运行：

```bash
python -m src.unet.train --config src/unet/configs/<run-config>.json
```

先核对具体run的配置、初始化checkpoint、数据CSV与latent manifest、VAE scale/shift、Writer/Script映射、采样器和评测身份；旧配置并不保证对应的模型权重或依赖仍在本地。已部署服务应按[运维手册](docs/deployment/README.md)操作。

实验身份表、原始指标和来源文件是结论的依据。开发摘要不能代替逐run配置、completion、checkpoint身份和评测协议；跨数据版本或跨评测协议的分数不得拼成单一排行榜。
