# S4 书家专项后训练：宋徽宗与怀素

远端：96，`/root/Workspace/xy/DiT`。只用 GPU1，tmux `writer_specialist`。
正式二值GT产物根目录：`assets/writer_specialist_binary_20261117`。
灰度试跑保留于`assets/writer_specialist_20261117`，已停止，不能混入正式分支结论。

## 基座、数据与隔离

- 两个独立分支均从 `assets/new8_20261115/runs/S4_binary_scratch/checkpoints/0030000.pt` 的 EMA 开始。
- S4 原 VAE：`pretrained_models/sd-vae-ft-ema`，latent=`(posterior.mode()-1.227033472576295)*0.17382337054525954`；不用 Moss/Flux VAE。
- 真实 GT 来自 `assets/new8_20261115/train.csv` 对应的原S4训练样本，**灰度阈值128二值化后**重新编码，不使用 Klein 目标。与S4原二值GT核对，不恢复原扫描底纹。
- 两位书家各留出32张。训练数量以二值去重后的`data/READY.json`为准（灰度试跑1807/1823，仅供参考）。独立缓存`data/{latents.npy,pixels.npy,rows.json,split.json,READY.json}`。
- 训练排除专项留出及 test200 中该书家的字符，排除重复图像哈希；留出按字符和图像来源身份去重。不是排除整个数据集来源（例如 mccd）。
- 固定面板包含「持、樂」及「來、倫」；原图第三字ID314141，CSV实际标注「穡」，不是方案写的「檣」。保留原ID与标签，不擅自改字。全部原主干冻结，仅训练独立32维书家向量与三个I1位置的空间残差；H2另加16²、8² STD残差，不改32²直接路径。
- 非目标书家直接保持原计算；混合批次、非零适配器扰动检查已验证其他书家与null输出逐位一致，初始全部输出亦一致。

## 顺序与训练设置

|阶段|起点|更新数|目标|STD|
|---|---|---:|---|---|
|S1|base30k|3000|真实GT FM|与基座一致：固定σ=.65，aug=off|
|S2|S1 EMA|2500|FM + 宽度代理 + patch FFL|固定σ=.65|
|H1|base30k，独立分支|3000|真实GT FM|新增Strong|
|H2|H1 EMA|4000|真实GT FM，风格与内容适配器|Strong|

batch256/micro128；AdamW，峰值LR3e-5、warmup100、余弦衰减至10%、WD .02、clip1、EMA .999并前期ramp。原logit-normal时间采样和writer/script dropout保留。单书家数据无法保持原跨书家pair_fraction=.30，使用独立随机采样，不声称严格复刻S4配方。

Strong复用Top8已校验glyph bank，base30k时钟混合权重clean/light/medium/strong=.20/.25/.40/.15。**原二值S4实际上aug=off；这里是新增实验设置。**

S2每步仅8张解码；额外t∈[.2,.5]的低噪声draw，不改变主FM的logit-normal采样。冻结decoder但保留对latent梯度；多尺度软腐蚀墨量比例匹配GT，轻微低通后patchwise FFL。每次更新实测梯度，宽度/频率各不超过FM梯度范数4%，合计上界8%，避免扫描噪点主导。

辅助decoder反传必须BF16：最小反传检查中FP16的空间平均损失梯度下溢为零，已加非零梯度门禁；原数据编码仍遵循S4原FP16坐标配方。

每250步更新可恢复`latest.pt`（含优化器和随机状态），每1000步保留适配器快照并评估专项32张；阶段末增加test200、7个错误writer的配对FM风险及精确隔离校验。父阶段EMA用于新阶段初始化，新优化器与warmup；单阶段中断从latest继续，不从头覆盖。

总时长硬上限18h（每次队列调用含评测），不会把未完成阶段记作完成。

## P0与评测边界

灰度试跑S1@1k：专项32张SSIM .6553→.5845，Ink-IoU .4587→.4478，并出现大量噪点；骨架召回升高不能单独证明改善。此试跑误用了二值化前的扫描GT，与此前数据约定冲突，已归档，正式分支重新从base30k启动，不继承其适配器。

P0含原灰度与二值GT往返，原图/重建/二值/重建四列，`P0_writer{3,6}.png`，细节与统计在`P0_metrics.json`、`P0_summary.json`。

P0复核另按书体拆分，见P0_summary_v2.json：宋徽宗楷书20张，骨架召回99.84%，平均笔宽中位数7.65→7.68px；暂未显示瘦金体主要瓶颈在VAE。阈值与2px容差仍可能掩盖个别缺笔，需看放大图。

64张留出图的灰度往返：Writer3骨架2px召回98.31%，平均逐图笔宽中位数8.97→8.84px；Writer6骨架2px召回98.77%。Writer3混合楷/草，不能把这个总体统计当作纯瘦金体结论。VAE并未显示总体增粗，但不能据此声称每个细小部件都保留。

骨架使用真正Zhang-Suen细化；笔宽是骨架位置2×EDT、阈值128。细线定义≤4px；无细线支持的样本须单独记录，不能误读为真实细线恢复。连接分量计数仅为描述，**不是已标注粘连率**。SSIM/IoU和几何指标不能替代草法、字符正确性与审美人工核验。未接OCR/书家识别器，不报告这些缺失指标。

对比：专项base、Writer3额外pt_B，以及阶段EMA。同图ID固定噪声、Heun50/NFE100、CFG1。总体test200与专项字符留出分别报告；专项字符对于原30k基座可能见过，只对本轮后训练保证不泄漏。

## 操作

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /usr/local/miniconda3/envs/py312/bin/python -u -m tools.writer_specialist.train
```

入口`tools/writer_specialist/{data,model,metrics,train,evaluate}.py`。状态`status.json`，队列`queue.log`与`queue.exit`，阶段`runs/{S1,S2,H1,H2}/complete.json`；仅complete文件可判定训练完成。队列结束由tmux `writer_report`聚合`results.json`、`REPORT.md`和两位书家各20张对比poster，缺失阶段明确标记pending。
