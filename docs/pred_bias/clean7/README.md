# clean7 原扫描训练集

3090 仓库根目录下的 `assets/clean7/` 约 1.3 GiB。102,508 张白底黑字 PNG，七位书家，楷行八槽，3,832 个字面，6,212 个书体与字面组合。王羲之保留楷、行两槽。保留旧 ID 和模型映射，训练表与 STD 索引中无草书。按图等概率训练，书家占比见 [summary.json](summary.json)。

## 如何审阅

[随机抽样](sample.png) 每行一个槽，固定种子 90，每槽无放回抽 10 张。每对左侧是训练图，右侧是 STD，显示时反色，存盘仍按模型约定用 255 表示墨。80 个 ID 和字面都与最终表一致。抽查中可见少量残点，不能据此推断全库准确率。

[定向复核](risk.png) 左侧为原扫描，右侧为二值图，标题先列原标签再列候选。只从数字和部分易错简体中按两视图较小增益选出 60 张，候选可能错误。根据原图改后为後两张、叶为葉两张、为为為两张、义为義一张。1047939 下横粘连，隔离。其余不自动替换。含既有修订共 [264 条变更](corrections.csv)。未把 Flux 作为训练图，也未把来源字段 dataset_group 当作图像路径。

## 筛选与验证

从原表排除草书 2,442 张，非草书待核 15,340 张、高风险 4,195 张和本轮新增隔离 1 张。逐条原因在数据集 audit/excluded.csv。复用上一轮全量质量记录，逐行重判。对 102,509 张非草书通过项用 CPU 重跑原图极性、去印、Otsu、颗粒抑制和留边，逐像素与上轮比对。最终独立复制训练 PNG 再检查摘要，无完全重复图，不保证近重复或原帖独立。复用像素相同的已有 VAE 编码，按 ID、文件名和顺序筛出 8 个分片并逐值回读。本轮没有启动 GPU 任务。

重建仅在空的新目录执行，依赖同机 master、raw_binary_v2、raw_binary_v3、denoised_v1 和 flux_clean 的候选特征。使用 s4_cpu_eval 环境，从仓库根目录依次执行以下命令。

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1
python -m tools.pred_bias.clean7.verify
python -m tools.pred_bias.clean7.sample
python -m tools.pred_bias.clean7.build
```

训练使用 [配置副本](s4.json) 对应的 assets/clean7/s4.json，入口为 tools/pred_bias/binary/train/train.py，输出为 runs/clean7/S4。此次只验证数据及加载配置。当前训练继续使用原数据。
## 2026-12-12 训练切换

3090 于 22:38 CST 启动 clean7_s4。使用 assets/clean7/s4.json，随机初始化，单种子 90，50,000 步，全局批量 512、微批 256，峰值学习率 6e-5，预热 1,500 步，EMA 0.999。书家编号沿用旧映射，八行表中只有七家参与训练。运行日志中 flux 是来源字段，目标像素均由原扫描生成。

保留 64×64 STD、书体和 R2/I1 局部书家调制，主损失为流匹配。旧 200 例开发面板中，同用包络的两组各续训 10K，配对加速度差监督相对仅包络的 SSIM 提高 0.006284，LPIPS 降低 0.003036，骨架指标区间跨零。[实验依据](../priors.md)支持后续在同一父点试 25% 配对加 Δv，首轮 50K 未加。IA 和同字残差先用来评测，尚未证实能改善生成。

复现启动前在新运行目录 runs/clean7 放置与 assets/clean7/corrections.csv 完全相同的修订表，供训练入口记录摘要。执行 python tools/pred_bias/binary/train/train.py --config assets/clean7/s4.json。现有运行的身份、日志和权重在 runs/clean7/S4 下，不能用旧数据集检查点恢复。

## 4090 同字异书家配对实验

两机都从头训练 50K，seed 90，batch 512，微批 256，学习率和 EMA 保持一致。4090 使用 [配对配置](../../../tools/pred_bias/binary/train/clean7_pair.json)。每批前 128 张组成 64 对，其余 384 张按原权重抽取。配对按字面和书体分组，组内选择两位不同书家。首个 1,000 步采样周期实查 64,000 对，全部符合条件，共有 3,735 个可配对组。

所有样本参与流匹配。配对分支在 t=1 固定相同噪声、STD 与书体，监督不同书家预测速度之差接近反向潜变量差。校准时辅助梯度范数目标为主梯度的 25%，与配对样本占 25% 是两个独立设定。首次尝试在第 0 步校准触发了梯度保护，未完成参数更新，日志保存在 step0_probe。正式训练从首批使用配对采样，前 100 步仅优化主损失，第 101 次更新开始计算速度差。首次试跑每 50 步校准，第 100 步的权重 24563 到第 150 步降至 205，期间裁剪前梯度范数一度达到 214。修订版只对此组启用逐步校准，其他实验保持每 500 步一次。未加空间包络、前景权重或分类器。比较结果同时包含配对采样与速度差监督的影响。

4090 的 DiT 工作树在 /root/Workspace/DiT。assets/clean7 下的 images 和 std_bbox64 链接到同机 Font-S4/assets/clean7_3090_snapshot。清单与修订表和 3090 摘要相同。原快照未带潜变量，保留原快照不变，使用同一 VAE 权重在本机重建。首 10,000 行 ID 顺序一致，两机潜变量标准差分别为 1.007979 和 1.007979（六位小数），FP16 数值有微小差异。不要将跨设备结果当作逐位一致的单变量实验。

在 4090 仓库根目录使用 /opt/conda/envs/cu121/bin/python。仅在无缓存的独立数据目录执行第一行。训练日志位于 runs/clean7_pair/train.log 和 runs/clean7_pair/S4/train.jsonl。续跑时提供该组最新完整检查点作为 --resume。

```bash
python tools/pred_bias/binary/cache.py --clean7
python tools/pred_bias/binary/train/train.py --config tools/pred_bias/binary/train/clean7_pair.json
```

## 12 月 13 日中午的生成图

[同噪声局部对照](posters/compare.png) · [纯 S4 40K](posters/clean7_40000.png) · [配对 40K](posters/clean7_pair_40000.png) · [配对 50K](posters/clean7_pair_50000.png)

每组 20 字 × 8 槽，EMA、Heun 50 步、CFG 1，各字使用 121201 至 121220 的独立种子，跨槽跨模型共享。取训练清单中每个字与槽的第一张作为固定参考。单格为 8×8 与 16×16 墨迹分布拼接后的余弦，参考 ID 和权重标记见 [逐格记录](posters/metrics.json)。三组均值依次为 0.7080、0.7304、0.7338。40K 时配对组有 89/160 格提高，按字平均 14/20 提高。宋徽宗一槽从 0.833 提高到 0.943，贡献约六成总增量。训练内参考图可能被记忆，未验证未见字泛化或书家辨识率。

配对版欧阳询“其”到 50K 两点更完整，但“可”的口仍断开。米芾“後”的参考图和配对输出上沿都有横线，清洗仍有残留。单凭这些例子不能确定模型复制了哪一张训练图。
