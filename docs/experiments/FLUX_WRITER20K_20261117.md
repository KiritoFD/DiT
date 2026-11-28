# S4 20k + 宋徽宗/怀素 FLUX 目标

状态：宋徽宗、怀素两个分支各1000步均已完成。2026-11-21追加完成全部15个checkpoint、每个200张的8书家整体评测，SSIM及LPIPS-VGG明细完整。

远端96项目 `/root/Workspace/xy/DiT`，准备结果 `assets/flux_writer20k_20261117/plan.json`。

- 基模：`assets/new8_20261115/runs/S4_binary_scratch/checkpoints/0020000.pt`，原S4 20k，两个分支分别初始化，保留原R2/I1结构。
- 目标：现存 FLUX.2 Klein 4B、256×256 优化图；宋徽宗1807张，怀素1823张。只使用对应书家优化图，不混入其他书家，不用原GT回填缺失目标。
- 训练CSV：`writer3_train.csv`、`writer6_train.csv`；latent目录 `latents_writer3`、`latents_writer6`，均位于上述准备目录。
- latent直接从 `assets/klein_quality256_capacity/latents_s4` 按img_id提取，逐ID完整覆盖。原S4 VAE，SF=.17382337054525954，SHIFT=1.227033472576295；优化图不额外二值化、不重编码，不使用FLUX/Moss VAE。
- 沿用上轮字符隔离：每位书家32张留出GT；这些字符不进入本次训练。留出中已有FLUX优化图的分别11张、7张，可用于GT/FLUX/20k/30k并排检查；其余留出不伪造FLUX参考。

实际短试设置：原FM、全模型低LR适配，不新增adapter、不加width/FFL、不额外引入Strong STD；固定σ=.65、aug=off。峰值LR1e-5、warmup100、各1000更新、每250更新保存和评测，batch256/micro128。AdamW WD=.02、clip1、EMA=.999；两个分支各自严格从20k EMA加载，使用新优化器，不校准或改写原注入增益。

入口`tools/flux_writer20k/run.py`。目标latent按img_id与训练CSV精确对齐；复用原S4的FM/dropout步骤。原主干可训练参数按原配置保留，两分支各自保存完整原S4权重，不承诺其他书家的输出保持不变。

产物位于`assets/flux_writer20k_20261117`：

- `status.json`、`queue.log`、`queue.exit`：状态、日志、进程退出码。
- `runs/writer{3,6}/checkpoint_{0250,0500,0750,1000}.pt`：包含原结构raw/EMA、优化器和随机状态的可恢复边界；`latest.pt`为最后完整边界的链接。
- `runs/writer{3,6}/complete.json`：仅训练和阶段评测全部完成后生成。
- `eval/writer{3,6}/{0000,0250,0500,0750,1000}`：固定噪声Heun50/CFG1，32张原GT评测；另对实际存在的11/7张留出FLUX目标评分，保存`poster20.png`与`paired.png`。

停止会保存边界并退出，不继续下一个分支；再次执行入口从latest继续，已完成分支直接跳过。训练中断或机器重启后不会自动伪报完成。

20k是否优于30k需固定相同噪声、同采样协议对照。重点查看FLUX目标是否补全缺笔、保持草法，以及后训练是否接近该目标；不能以FM loss下降或笔宽统计单独判定成功。原GT仍用于留出评测。

## 全8人评测结果（2026-11-21）

结果目录`assets/flux_writer20k_20261117/all8_test200_20261121`：`ALL_METRICS.md`为逐书家及整体完整表，`ssim_all8.csv`、`lpips_all8.csv`为数值表，`all_metrics.json`含协议和训练MSE来源。15个checkpoint各200张全部重新以相同EMA/Heun50/CFG1/逐图噪声生成，覆盖8人；不是此前每书家32张专项指标。

原二值GT阈值128，预测不二值化。SSIM在CPU上按256灰度/Gaussian11/σ1.5计算。LPIPS-VGG v0.1按256 RGB/[-1,1]/FP32在GPU1剩余显存计算。两进程均受独立显存上限约束。整体均值按200图平均，另存8书家等权均值。

整体SSIM最高：怀素FLUX+1000，0.567044；整体LPIPS最低：怀素FLUX+750，0.374394。各书家指标需查看完整表，不能用整体排名代替对应书家的效果。

本地可视化`all8_metrics.png`、`all8_metrics.svg`，横轴固定8位书家，上下两个面板分别为SSIM和LPIPS，展示全部15个checkpoint。重建脚本`tools/flux_writer20k/plot_all8.py`。
