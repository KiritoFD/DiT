# K / S4 / S5 配方考古与资产处置

核对日期：2026-11-30。范围按要求限定为 DiT 的 K、S4、S5 三个模型家族；不把同名配方、不同评测协议或计划中的阶段合并成一个实验。4090 资产通过现有 SSH 只读核对；本地权重以文件实际存在为准，不计算 checkpoint hash。

## 结论速览

| 家族 | 配方身份 | 结果与结论 | 权重处置 |
|---|---|---|---|
| K | P125 47-writer 预训练链，经 P3A@20k 后由 C31-A 延到 step 43,429；属于 R2(Local CNN)×I3，非 matrix64 S5 | val100 n=100：SSIM .5946、LPIPS .3462、Ink-IoU .2886、Frag 2.658、OCR 77.78%；历史方向分 .5571 的配对口径为另一配置/1350 对，不能和 S4/S5 的 E-G AUC 拼成一个排名 | K@43429 已在本地 `rescue_4090_20261105/ckpt/K_0043429.pt`，需留存；同一 run 的低步快照已清，最终点保留 |
| S4 | matrix64 从零训练：R2(Local CNN)×I1(Spatial AdaGN)，10 writers×3 scripts，4090 | @50k val100 n=100：SSIM .59875、LPIPS .34055、Ink-IoU .29513、Frag 2.299、OCR 77.78%、旧 E-G AUC 84.91%。局部覆盖/碎片优于 S0，SSIM 与 LPIPS 略逊 S0；不是全指标冠军 | 本地有 S4@51024（不完整续训点），4090 另留 S4@50000。matrix64 中间 checkpoint 已按 run 删除；两份末端权重留存，50k 正式评测点建议补本地备份 |
| S5 | matrix64 从零训练：R3(Local Attention)×I1(Cross-Attention)，10 writers×3 scripts；48 机器训练 | @50k val100：SSIM .59750、LPIPS .34246、Ink-IoU .28509、Frag 2.385；旧 E-G AUC 87.98%，新 v2 E-G AUC 89.99%（不可混协议）。85k heldout187 OCR 三 seed 75.44/78.95/75.44%，E-G 87.68/84.17/86.17%。支持相对 S0 的 Writer 信号，但独立 HWD 跨字仅 51–54%，且 S5 对 S4 的配对宏 AUC CI 跨零 | 4090 有独立推理/评测副本 `assets/sweep_models/S5_0085000.pt`；本地 G 盘检查未找到 S5@85k 权重，只有指标/文档。保留 85k 和 50k 评测点；需从 4090 拉回本地备份 |

## 配方谱系：同名不代表同一模型

`S4/S5` 最初是 2026-10-27 matrix64 的 scratch 训练对照。S4 固定 Local CNN 表征、改变为 Spatial AdaGN 注入；S5 固定局部 Attention 表征并使用 Cross-Attention。二者共用 Top10/3书体的数据合同、seed 90、global batch 512、compile、EMA；每 5k 产出快照。S 组比较设计用于分离表征与注入的组合效果。

2026-10-29 的 focused85k 计划从 S0/S4 的 50k 与 S5 的 50k checkpoint 完整恢复 raw、optimizer、EMA、RNG，各增加 35k updates。计划目标不是结果：S4 最终因安全时限在 step 51,024 停止，不能称作 S4@85k。S5@85k 则在 48 完成。

K 是另一条训练谱系。它从 47-writer P125 预训练阶段进入 P75 的 Top10 后训练，再由 C31-A 从 P3A@20k 初始化并继续到 step 43,429。命名 K 是后续评测中的别名，架构为 R2×I3。P125 的某些方案文字曾称目标为“S5 Local Attention + Cross-Attention”，但实际 P0 spec/张量迁移记录对应 Local CNN 表征；因此不能因为叫 K 或文案写了 S5 就认定其等同 matrix64 S5。

P0→S4 的迁移审计记录显示 333/333 backbone 张量逐项相同、18/18 R2 张量被继承，I3 专属 16 个张量丢弃，12 个 I1 张量新初始化；另有两个 writer embedding table 从 48 行改成 11 行。该审计证明迁移接线，不证明 K 与 matrix64 S4/S5 是同一条训练轨迹。

## 50k 同组对照

| 配方 | SSIM↑ | LPIPS↓ | Ink-IoU↑ | Frag↓ | OCR | Writer/E-G 读数 |
|---|---:|---:|---:|---:|---:|---|
| S0：Vector×Global AdaGN | .60275 | .33950 | .28587 | 2.627 | 71.11% (`64/90`) | 旧 E-G 82.13；新 v2 E-G 83.86 |
| S4：Local CNN×Spatial AdaGN | .59875 | .34055 | **.29513** | **2.299** | 77.78% (`70/90`) | 旧 E-G 84.91；新 v2 E-G 85.89 |
| S5：Local Attention×Cross-Attention | .59750 | .34246 | .28509 | 2.385 | 50k OCR 不齐 | 旧 E-G 87.98；新 v2 E-G 89.99 |
| K：P125/P75/C31-A，47-writer | .59457 | .34621 | .28857 | 2.658 | 77.78% (`70/90`) | direction .5571；非 E-G 指标，不可并表替代 |

S4 是内容/覆盖折中点，而 S5 是书家识别候选；S0 在 SSIM/LPIPS 上更好。按 98 个共同有效字、字符聚类 bootstrap 的 S5−S0 Writer 宏 AUC 差为 +5.73pp [1.65, 9.84]，S5−S4 为 +2.92pp [-0.33, 6.22]。所以 S5 相对 S0 的信号较清楚，但 S5 相对 S4 尚未稳定胜出。不同 E-G 版本的 82.13/87.98 与 83.86/89.99 不混为同一列或同一裁判。

## 85k 续训与停止点

- S0@85k：heldout187 OCR 81.29%；另有 100 字评测 SSIM 0.6000。两个集合不同，不与 50k val100 直接相减。
- S5@85k：heldout187 OCR 三 seed 为 75.44/78.95/75.44%，同组 GT sanity 约 89.5%；heldout187 E-G 三 seed 为 87.68/84.17/86.17%。不同噪声 seed 的结果不与 50k 单 seed 做伪配对。
- S4：安全续训实际 stopped=true、return code 75，最后完整 step 51,024。按 50k 同组评测可作 S4 的有效结果；没有 S4@85k。
- HWD官方特征对 S0/S4/S5 的评测存在，但真迹跨字 GT AUC 只有约51–54%，不足以作为独立书家身份裁判。CHAED Ridge 留字 MAE 17.97 vs 均值18.32、PCC .071，未校准通过，不能补作审美分数。

## 文件清点及处理

### K

- 4090 训练/权重：`/root/Workspace/xy/DiT/assets/p125_20261030/`（P0–P3阶段）、`/root/Workspace/xy/DiT/assets/abc_20261031/execution/runs/A/`（P3A起点、step 43,429 终点、completion/config/identity、评测 JSON/CSV/海报）、评测别名 `/root/Workspace/xy/DiT/assets/sweep_models/K_0043429.pt`。
- 本地实体模型：`G:\GitHub\DiT\rescue_4090_20261105\ckpt\K_0043429.pt`，约1.71GiB。K 终点**本地已有**，留存，不重复拉回。
- P125 run 内被删的训练快照已由本轮清理清单记录；每段保留该 run 的最大步数 checkpoint。P3A/P3B 是独立训练 run，因此各自终点保留，不互相覆盖。
- K 的真实配置、迁移和各阶段资产依据：`docs/TRAINING_RECIPES_S4_S5_K.md`、`docs/1031/P0_TO_S4_MIGRATION.md`、`docs/1031/GAR_DECODER.md`、`assets/abc_20261031/execution/runs/A/`。

### S4

- 4090 正式50k run：`/root/Workspace/xy/DiT/assets/style_matrix_20261027/matrix64/4090/execution/runs/S4/`；保留最高步数 0050000.pt、`.done`、resolved_config、identity、completion、train log、diagnostics 与 `evaluations/0050000/`。旧中间权重已经删除，逐文件记录在远端 `assets/disk_cleanup_20261130_final_ckpt.json`。
- 4090 focused 续训：`/root/Workspace/xy/DiT/assets/style_focus_85k_20261029/4090/runs/S4/`，最终 0051024.pt。保留为被中止续训的最后可恢复点，不称为85k。
- 本地：`G:\GitHub\DiT\rescue_4090_20261105\ckpt\S4_0051024.pt` 存在；这是51,024点，不等于matrix64正式50k实体。50k权重目前本地未找到实体文件，文档/指标在本地。建议补拉回正式50k权重并一并保留51,024续训点。

### S5

- matrix64 训练在 48；matrix64 50k权重原路径应为 `assets/style_matrix_20261027/matrix64/48/execution/runs/S5/checkpoints/0050000.pt`；focused 完成点原路径应为 `assets/style_focus_85k_20261029/48_v3/runs/S5/checkpoints/0085000.pt`。4090 上能看到的不是48训练run目录，而是评测复制件。
- 4090 评测实体：`/root/Workspace/xy/DiT/assets/sweep_models/S5_0085000.pt`，约1.72GiB；留存。`S5run/evaluations/0085000/` 含 shared-training、original-val100、heldout187 三seed的 result.json、metrics、protocol、complete 文件；这些指标和协议文件需留存。
- 本地 G 盘未找到 S5@85k checkpoint，也未找到 S5@50k实体。现有 `docs/ckpts.md` 表明过去将 S5@85k 当推理包默认权重，但当前 G 盘目录已无 bundle tar 或模型实体可作为已验证备份。分类：**需要从48/4090恢复源文件或从4090 sweep评测副本拉回本地**。不以评测海报代替权重备份。

### 本轮已删中间点

本轮在4090 DiT目录中，matrix64 S4由11个真实 checkpoint 留1个50k终点，删10个；K 前序多阶段 run 各按自己的最大实际步数留终点；S4 85k 续训7个点留51,024、删6个；其余独立训练 run 同样保留最高实际步数终点。逐路径manifest：`/root/Workspace/xy/DiT/assets/disk_cleanup_20261130_final_ckpt.json`，累计删除213个训练/复制 checkpoint 文件，释放约243.42GiB。`.done`、指标、图像、配置、identity 不在删除清单内。

## 建议处置表

| 项目 | 分类 | 理由/动作 |
|---|---|---|
| K@43429 + P3A/P3B、P0–P3各自末端 | **需要留存** | K是47-writer训练链唯一末端；P3A与P3B是不同监督对照，不能只留较高分者 |
| S4 matrix64@50k | **需要留存；建议拉回本地** | 50k同组正式结果点；本地只有51,024续训权重，未找到50k实体 |
| S4 focused@51024 | **需要留存** | 完整安全停止点，能复现51,024状态；不可标85k |
| S5@50k、S5@85k | **需要留存；需要拉回本地** | 50k是架构对照，85k是验证风格候选的训练端点；当前本地无实体 checkpoint |
| 每条训练run的其余checkpoint | **可以删除** | 绝大多数中间快照可从终点配方重训或复用最终权重；本轮已按各run分组删除。若要恢复历史曲线，应保留 metrics/JSON，不必保留完整模型快照 |
| `evaluations/*/result.json`、协议、CSV、海报和训练identity | **需要留存** | 指标是已发生结果的唯一/最便宜证据，删除权重后应保留这些数值证据 |
| S5 评测目录中的图像与三个协议 JSON | **需要留存** | 它们对应不同数据面板；不能拿一个面板指标替代其它面板 |

## 本地与4090的Git/空间边界

- 本地文档仓库是 `G:\GitHub\DiT`；本地有既存未提交 `Disk.md` 和未跟踪 `DiT_ckpts_96/`。提交时只暂存并提交本文件，不纳入这两项既存变更。
- 4090 DiT `.git` 约50GiB，松散 Git 对象占约49GiB；`fsck` 显示大量不可达对象，但GitHub Desktop/T3在本地有锁/临时对象，且远端WEAVE正在训练。本文件不做 `gc`/prune/repack/历史重写。应在确认两端均无人写入、先备份refs和工作树后，另开任务处理 Git 历史。
- 本文是在 DiT 本地文档仓库记录远端观测；不包含向本地传输 S4/S5 权重，不把远端可读误报成本地备份完成。
