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
