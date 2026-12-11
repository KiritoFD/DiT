# 研究演进：从条件可行性到生成latent诊断

本文重建的是方法与问题变化，不是声称每个版本构成了一条单变量、单调变好的模型链。指标只在真实协议、数据、VAE和模型身份一致时比较。

## 2026-08：像素DDPM、latent转换与flow已经并行出现

项目先用DiT探索书法条件生成，约束包括Writer、Script和Character三因素组合。8月15日factorized三条件实验记录147,841行、93,738个不重复三元组，预设35,516,430个格中覆盖0.264%；观测格81.98%只有一个图。它回答数据支持度和组合泛化是否可行，第一版训练还没跑完便处在早期阶段。早期资料既有像素DDPM（s2–s11），也有latent DDPM（s12–s14）；8月后段已经有latent Flow Matching系列（s15/s17/s18/s20）。所以历史不应写成“9月首次将DDPM换为FM”。

8月29日清理归档指出77个run中历史像素和latent的eval集合/指标定义不相同；其中s15/s17/s18/s19部分同口径复评只有指定`eval_strict_midclean`表能比较。归档表里所谓“数据+0.087、新架构+0.013”是绑定这些具体run实例、对应配方和`eval_strict_midclean` CSV的历史归因总结；不能推广成普遍数据或架构效应，也不能替代逐run身份核验。

**当时获得的认识：** 数据格极稀疏、多因素泛化需要区分组合定义；早期评测成绩高度依赖pixel/latent、训练集、sampler和评测协议。**边界：** 缺少完整可用的checkpoint和逐run源码时，不能恢复全部实验的严格身份。

## 2026-09：STD空间条件、条件融合、两阶段分支

9月初`v10a/v10b`等运行尝试让标准字形空间图承担新字符内容条件，并减弱/移除离散char表。原始运行CSV给v10b多个实例的`diffusion_type=flow`；封存v10b c41x-cos-e实例checkpoint到390k；旧总览曾报410k，max-step计划与已观察终点不能混写。旧评测记录Seen SSIM 0.741左右和Strict约0.506（同代原生协议），但当年将其解读为“彻底解决开集”的文案太强：标签/STD来源、评测索引与字符身份曾发生错位，条件通路可用不等于可辨字符质量和严格零样本已达标。

后续尝试全局池化空间条件、跨注意力、AdaLN/AdaGN、多通道结构loss及REPA。现有历史归档记录v12全局池化后字符局部几何定位受损；v11多通道/结构辅助目标加大计算，但不同日志写法不能形成一组严格match的架构排名。v13清洗集与轻量条件组合后旧Strict约.5713，v14将writer×script离散类扩到87类并得到约.5764，但小类支持变薄。v15的低资源微调记录说明快速适配有可行性信号，不等价于跨所有Writer的少样本因果实验。

9月下旬的SkelNet把结构预测与纹理渲染分为两阶段。之后审计发现stage1字符条件曾被固定为零，`eval_blend_alpha=.5`把标准骨架掺入预测结果，骨架SSIM还可能与IoU方向相反。10月3日归档了v24–v45分支并重回单阶段条件成像路线。这些历史事故削弱了旧两阶段高分的可解释性，但不会让原始训练/指标记录失去价值。

**认知变化：** 条件张量可能在数学上有信息，但归一化、注入层和数据身份会决定其是否进入预测；中间骨架要满足部署时能获得的条件并在独立IoU/笔画指标上成立。

## 2026-10上旬：同时保存开放字路线与闭集画质上限

项目又探索character table、C2OT、增强与Calli-VAE等路线。v68同协议长跑在`points_all.csv`所选instance@200k的SSIM为.614868；v70 STD路线@5k实际比v68高.01164，但到65k落后.02977。这提示模型早期条件使用/优化速度与后期能力可能不同，不支持“STD天生低上限”。v72@50k为.599918，比v68同step高.02984，但其VAE、缓存scale和增强配置同时变化，不能把增量归因给VAE。

VAE往返、高频和latent比例问题被集中审计。数据训练中改变VAE或scale意味着生成器学习目标也随之改变。于是项目从“更好的静态重建是否直接等于更好的生成”转向分拆encoder压缩、latent建模和decoder映射。

## 2026-10中下旬：卷积U-Net深化与Writer/STD机制矩阵

U-Net由较浅、较窄底座扩展到[192,384,576]和多残差块，Deep-Sym4报告114,003,044参数、@75k SSIM .6132。它是值得保留的高质量历史模型；但结构、训练步数、Gate状态和调度变化同时发生，因此尚无纯参数量归因。

10月26–28日S/J矩阵从相同U-Net底座分别测试Writer表示、注入和Decoder目标。正式S0/S1/S4在50k/val100的S0内容指标强，S4 Ink-IoU点估计高，S1低Frag但偏粗；S4的S0配对差大多CI跨0。J2/J3在heldout187@5k带来像素/感知分数改善，但拓扑和Writer指标未同步改善。这轮研究把“是不是模型使用了Writer”和“Decoder是否改善外观”拆为不同问题。

这里有正式命名变更：较早实现草案的S1/S4 R-I映射与正式scratch/matrix64不相同；P125的S5又有另一套别名。统一实验台账必须使用config中的`style_matrix_repr`和`style_matrix_injection`，保留历史名称别名，不按短名猜结构。

## 2026-10末–11月：迁移、Writer专项、Decoder后训练与诊断

预训练迁移链含47 Writer通用stage与Top10迁移、S4/S5 scratch、K及P125等。K不是单段训练：包含P0、迁移桥、P1/P2、P3A分叉和C31-A延长；名义P3B E-G因`eg_skipped=true`未起效。P75的配置/等效Top10 exposure、学习率及checkpoint架构身份曾需要复核。故“迁移胜过从头”“E-G提升最大”必须绑定具体权重、目标曝光及正确评测路径。

固定Generator只换Decoder可改善画面均值，但早期D1b评测没有实际换装；一度把stock decoder分数误记为新Decoder分数。K latent oracle显示真实字经VAE往返Frag约1.029，而生成样本2.657、重编码再解码2.606，促使诊断优先看生成latent。P0.5软拓扑loss首版极性错误制造了假收益；修复后拓扑项相对纯重建的增益没有确证。其后方法要求保留正/负案例、图像身份与指标定义，不以单一Frag判断修复成功。

同一时期，D1c@1000权重曾因只查run局部评测目录、漏查中央registry而被误删；中央`assets/d_20261101/eval/D1c_s1000/eval.json`及配套DONE仍证明存在N=100评测（SSIM .59457、LPIPS .34621、InkIoU .28857、OCR top1 77.78），但权重SHA `71fc533e…527b276`未找到可恢复副本。评测与协议保留，checkpoint无法原样恢复。完整勘误、删除范围和复核教训见[清理记录](../../maintenance/cleanup.md#2026-12-10-d系预检与废弃分支checkpoint批次)；以后删除权重必须先核对中央eval registry。

## 2026-11末–12月：Top8主线和局部专项的边界

Top8 full-clean、support sampling、foreground FM、std_envelope、Decoder polish、mass_ortho和Flow-DPO等属于不同状态的实验系列。需要核对最新配置、run marker、complete JSON、权重SHA与固定评测，不能从历史计划或时间戳把它们都写成完成。

特别边界：pair110在复用eval200面板出现SSIM/LPIPS/Ink-IoU改善，但该面板参与筛选且没有第二seed；`std_envelope_pair`同时改了采样配对与Δv目标。后续本地快照确认：FFT臂完成115k；pixel臂在修复cache错误后于113,890停止；LPIPS与50k臂未启动。area-match Qwen臂完成115k和112.5k/115k/VAE9k三档评测，checkpoint SHA为`20a35348…b2237`，但对应输出PNG未本地取得。area屏幕图、clean57k模型输出和raw-Qwen输出是不同资产，不能互相冒充。decoder polish只有step9,150日志与VAE9k权重，无10k终态marker；Mass-Ortho队列目录空、无completion/eval；Flow-DPO未启动。

宋徽宗专项有固定21项评测：楷书9项、草书12项，8/9楷书精确格支持≤1，9/9≤2；草书所在writer×script槽不在full-clean训练中。clean57k训练Poster和area筛查Poster分别展示训练输入与目标处理，不代表area-match生成器终点。唯一当前可视化的clean57k Kai9/Cursive12四列对照是pair110、112.5k和115k full-model clean57k评测，它们用于复用面板诊断，不是area-match Qwen arm。

## 研究认识的稳定版本

1. **任务有多目标。** 内容、Writer身份、墨迹几何、审美和未见字泛化需要分开测；任何单指标不形成完整排序。
2. **书法的有效监督支持不等于图像数。** 同字多作品、来源独立性与标签可靠度决定可辨认的真实风格分布；离散格覆盖低、单例多会限制泛化。
3. **空间条件是结构先验，不是输出保证。** 模型既要能看到拓扑，也要在噪声时间、Writer swap和最终图像中体现条件响应。
4. **生成器、latent和Decoder的失败要分开诊断。** 真迹过VAE质量高，不能证明生成latent对；decoder finetune的像素提升不等于补笔。
5. **容量和训练长度是常见混杂。** 增大模型、改变数据、延长训练和替换loss同时发生时，只能报告整体方案的结果。
6. **不确定性与身份是研究结果的一部分。** seed、checkpoint SHA、数据合同、评估PNG/ID缺失应标UNKNOWN，而不从旧总结补齐。

## 关键时间线证据和缺口

- 2026-08：[5-script实验设计及早期真实运行](../../../docs/experiments/2026-08-15-factorized-3cond.md)、[8月29日运行归档](../../../docs/archive/system_notes/12_experiments_archive_20260829.md)。
- 2026-09：[499行运行表](../../../docs/experiments/all_runs_20261005.csv)、[两阶段勘误](../../../docs/experiments/2026-10-03-twostage-archive.md)。
- 2026-10：[v68/v70曲线复核](../../../docs/1031/06_RAW_DATA_RECONCILIATION.md)、[S/J矩阵原始结果](../../../docs/1028/README.md)、[VAE latent合同](../../../docs/vae_latent_contract.md)。
- 2026-11：[S4/S5/K identity recipe](../../../docs/TRAINING_RECIPES_S4_S5_K.md)、[latent oracle](../../../docs/1031/P0_LATENT_ORACLE.md)、[GAR交叉Decoder审计](../../../docs/1031/GAR_DECODER.md)。
- 2026-12：[Top8 posttrain近期档案](../../../docs/122/README.md)、[数据与Qwen专项](../../../docs/125/README.md)。这些文件的状态需要和现行queue、结果marker联读。

缺口：本篇是主题级路线重建，不是最终实验台账。每个run的正式状态、resolved config、初始化SHA、数据和VAE身份、机器、seed、评测协议和checkpoint都由主台账逐行保存；只要原始字段缺失，即使阶段总结写出“完成”，仍需标为待核。
