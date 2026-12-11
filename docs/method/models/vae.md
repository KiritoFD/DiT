# VAE与Decoder：像素瓶颈、latent身份和后训练边界

## 两个不同的质量链路

观测图像由三部分共同产生：训练目标与数据定义latent，生成器建模latent分布，Decoder将latent还原到像素。GT→VAE→Decoder的往返测试回答编码/解码压缩是否破坏真迹；生成latent的破碎结构是否由生成器或Decoder产生，则需要固定两者进行交叉检查。只报VAE重建SSIM不能判断生成模型问题。

## 必须绑定的latent合同

仓库[latent合同](../../../docs/vae_latent_contract.md)定义`z_stored=(z_raw-shift)*sf`，解码为`decode(z_stored/sf+shift)`，要求VAE权重/PROVENANCE、posterior sample/mode、SF、SHIFT、shard身份及eval decoder一致绑定。对照值来自契约页当时的187张校准评测：SD-VAE raw std约5.87，以SF约.18215后stored std≈1.070、shift=0；Calli冻结版本沿用旧SD scale后stored std=.198（设计目标附近应接近1）。此错误使噪声/数据幅度不匹配，主loss及绝对梯度阈值/辅助项相对权重都变了，因此v72不能当作“只换VAE结构”的因果对照。

项目里不同VAE各自不同合同，不能只凭“Calli”或“FLUX16ch”称呼合并：

| 分支/用途 | 潜码与证据 | 允许的结论 |
|---|---|---|
| SD-VAE-ft-EMA/Top10及Top8 base | Top10旧模式码常按`mode()*SF`储存、`decode(z/SF)`；Top8 binary、Top8 full-clean及clean latent以cache PROVENANCE为权威。后两者S4合同是sample/mode由实际artifact确定，SF=.17382337054525954、SHIFT=1.227033472576295。 | 名称同为SD VAE仍需绑定确切VAE文件、编码方式与数据shard；Top10 `SF=.18215, SHIFT=0`不能套到Top8。 |
| Calli-VAE冻结版/v72 | 旧v72使用Calli VAE训练latent时复用SD SF，latent std报告约.198，latent与noise的幅度比失衡；`vae_latent_contract.md`记录了该运行错误。 | 同步换VAE但scale/shard合同错时，FM路径、梯度幅度与权重含义均变；不说明Calli像素天生差。 |
| Calli DINO v1 (step12,500 freeze) | 393,486张unified_raw图；L1+1e-6 KL +0.1 DINO struct +0.5 DINO style；batch8×accum4、LR5e-5、20k计划，step12.5k冻结。187图往返PSNR31.21/SSIM.9822/topband .783/LPIPS .1281、posterior width .372、raw std1.085/mean−.1155。 | 重建SSIM较SD高但高频份额/LPIPS表现差。v72沿用SD latent scale后stored std .198是latent合同错误；不能解释成VAE解码像素必然变差。见[VAE recipe](../../../docs/vae_training_recipe.md)。 |
| Calli physics v2 (step20k) | 同4ch/f8 latent空间、干净SD-VAE初始化；L1+LPIPS(VGG)+.5 Laplacian+topband+1e−6 KL，warmup PatchGAN adaptive λ；batch8×accum4、20k。 | N=187记录PSNR34.04/SSIM.9949/topband .901/LPIPS.0135、ink=1.000、posterior width .277、raw std1.2052/mean−.0254、SF=.8298、SHIFT=−.0254。审计记GAN `λ≈.001`，其净收益未单独验证；不能把配方全部增益归GAN。仍未证明被当前Top8 generator checkpoint采用。见[VAE recipe](../../../docs/vae_training_recipe.md)。 |
| kl-f4 分辨率实验 | 3ch、f4 (256→64² latent)、55.3M参数；资料记128,842图、26 shards、SF=.102079、stored mean约−.056/std .984；单独benchmark报告MSE .074/SSIM .8699、100图round-trip MSE .00191/SSIM .9882。 | 改VAE同时变空间latent分辨率/通道；下游模型patch4、3ch并从头训练，不是SD VAE decoder替换测试，分数不可直接横比。见[管线](../../../tools/vae/DATA_PIPELINE.md)和[方案](../../../tools/vae/README.md)。 |
| Calli topband / v76-v77 line | 旧契约记录stored std约.204、topband重建指标另列；调用了不同posterior与topband损失。 | 没有同scale/数据/seed的生成对照时，不能作decoder优劣排名。 |
| SD-VAE v2 clean latent | 3090交付v2 clean使用SF .17382337054525954、SHIFT 1.227033472576295，12 shards覆盖48,573行；10,680 changed/restored重编码，37,893按img_id复用。 | 清洗tier和latent identity通过交付检查；并不代表新训练模型已完成。 |
| FLUX 16ch VAE | 老报告声称hf/skel上限改善，但仓库内尚缺能绑定权重SHA、latent shards、逐样本评测源的完整身份链；另有只掉2.3 dB的shift诊断。 | 不纳入严格Pareto或推为端到端模型胜出。 |

某旧技术文档称16ch FLUX-VAE把100图Skel-IoU从.7929升到.9942，并据此推导0.65“理论上限”；这些数字出自不同协议的报告，未在此处找到可绑定的逐样本原始结果和完整评测实现，因此不能纳入模型质量排名或作为工程极限证据。旧文档本身可作为待核验线索：[原技术报告](../../../docs/105/05_flux_16ch_vae_breakthrough_and_roadmap.md)。

## Decoder在哪里引入了破碎？

2026-11-02针对K做了100字latent oracle。原始[JSON](../../../assets/d_20261101/oracle/oracle.json)包含逐字值；同一报告给出汇总：GT真迹经VAE往返Frag 1.029、K生成输出2.657；把K latent解码输出重新编码再解码后Frag 2.606、墨量0.1801→0.1800。重编码后破碎形态大体保持，说明这些生成样本的破碎在同一编码/解码体系里较稳定；与真实GT往返的差距支持优先检查生成latent，但这不能直接证明错误严格发生在Decoder之前。GT/K线性中点Frag 6.679只说明所选端点之间的线性中间态不好；不能推出非线性latent优化一定无效。

这是一项固定VAE、100样本的诊断，不证明任何其他Decoder都无法修结构，也不是完整随机重采样实验。它支持优先研究生成器latent/训练目标，而不是仅训练Decoder来“补回”任意缺失笔画。

## Decoder后训练的像素收益

S/J组J0–J3在固定187字、5k单seed面板上比较：J0冻结Decoder的SSIM .6149、LPIPS-Alex .3220、Ink-IoU .3437、Frag 2.397；J2解冻Decoder并添加GT重建为.6198/.3150/.3447/2.236；J3为.6193/.3147/.3433/2.186。J2相对J0配对SSIM +.0049 [+.0039,+.0060]、LPIPS方向改善+.0069 [+.0061,+.0079]，但Skel-F1和Writer识别没有提升。它支持短程内局部成像改善，不支持字符结构或书风已经修复；指标来自评测用来筛选的heldout面板，不是独立test。

K起点的GAR Decoder-only记录了另一种外观后训练：以固定生成器训练49.5M Decoder参数672步，固定K、cfg=1。相较K的同面板基线（SSIM .594575、LPIPS .346214），GAR@672为.596863/.343268，但Frag为2.666，相对基线2.658略变坏；Ink-IoU小幅上升。作者发现标作`D1b_2500`的“干净对照”实际没有装载新Decoder，200张PNG与K逐字节相同；真正交叉解码`K_plus_D1dec`同generator得到.598173/.341561。该事故说明更换Decoder必须用`decoder_override`和PNG差异验证，不能仅依赖命令名称或指标表。参见[GAR报告](../../../docs/1031/GAR_DECODER.md)。

P0.5/VAE inversion历史里有两次不同的量化版本，不能并写为一个端点。**正确墨极性后的早期150步/worst-case预实验**仍由[P05报告](../../../docs/1031/P05_TOPOLOGY_LOSS.md)记作A 9.088→2.611、B→2.275；这只是早期、集合选择不同/预算较短的探索对照。该报告中random20的A 1.090→1.567和“符号修复前”的巨大clDice改善确属极性处理错误，作废。随后`ABC_INVERSION`在同样40个worst/random字上用各臂相对收敛（各组平均约464–517步、逐字最小255/最大600步）重跑并输出[最终机器JSON](../../../assets/d_20261101/p1abc/abc.json)：A纯L1+LPIPS+latent正则的worst20 `9.088→1.688`、ink retention .999、round-trip .0061；B+clDice worst20 `9.088→1.612`、ink .941、round-trip .0209；random20 A `1.090→1.199`、B `1.090→1.344`。最终同收敛JSON里B−A逐字均值worst20 `−.076±1.359`、random20 `+.144±1.141`，两组各11/20字B更好，故clDice相对A没有可测独立收益；这仍是n=40 latent inversion，不是U-Net训练。C墨量约束最终worst/random frag终点为6.286/3.405、ink retention .847/.808，属于独立负例。不得用2.611/2.275替代较长最终收敛对照，也不要把它们标成极性bug结果；只有1.567及首版软拓扑增益是极性错误造成而作废。

## 结论等级

- **VERIFIED**：VAE版本、scale/shift和posterior方式是训练数据身份的一部分；不同latent合同不能跨模型直接比较。
- **STRONGLY SUGGESTED**：该K检查中的断笔主要位于生成latent，而不是stock Decoder渲染阶段。
- **STRONGLY SUGGESTED**：可训练Decoder能改善某些像素/感知分数，但这些改善不能用来推出缺笔拓扑或Writer风格改善。
- **NOT TESTED充分**：Decoder是否能在更大的局部结构变化、分层Decoder或真实高质量笔触监督下稳定修复特定细笔；需配对固定latent、独立评测和原始图复核。
- **DISPROVEN（旧实现claim）**：P0.5第一版因极性错误而声称显著拓扑收益的结果作废，不能引用。

## 建议与UNKNOWN

先冻结并哈希Encoder、scale/shift和输入latent合同，再做同latent多Decoder交叉解码；同时度量局部笔宽、断笔/粘连双方向、Ink-IoU、OCR和盲读图。新VAE或重训encoder会改变latent问题本身，必须重编码数据并重新训练生成器，不能仅改推理scale来补救已有模型。

UNKNOWN：当前所审文件不能给所有VAE版本构建完整的权重SHA—latent shard—生成器checkpoint三方映射；早期16ch结果逐图证据待核；Decoder收益缺第二seed和独立测试。对文档中存在的VAE数字，应按报告、实验代码、机器可读源文件和实际模型实体分层登记。

## 原始证据

- [latent合同与scale历史错误](../../../docs/vae_latent_contract.md)。
- [VAE训练目标与Calli物理版实测报告](../../../docs/vae_training_recipe.md)：这里的GAN净增仍未独立验证；必须和权重/latent合同分开读。
- [较早kl-f4实验管线](../../../tools/vae/DATA_PIPELINE.md)与[方案说明](../../../tools/vae/README.md)：与SD-VAE分辨率、ch数和训练目标不同。
- [K latent oracle逐样本JSON](../../../assets/d_20261101/oracle/oracle.json)、[诊断解释和更正](../../../docs/1031/P0_LATENT_ORACLE.md)。
- [S/J J组完整指标](../../../docs/1028/metrics/J_full.md)、[原始J2结果](../../../docs/1028/raw/J2/result.json)。
- [GAR交叉解码及no-op勘误](../../../docs/1031/GAR_DECODER.md)。
- [P0.5初始结果及极性bug说明](../../../assets/d_20261101/p05/p05.json)、[旧首轮勘误](../../../docs/1031/P05_TOPOLOGY_LOSS.md)、[同一A/B/C收敛对照最终数值](../../../assets/d_20261101/p1abc/abc.json)、[最终解释与修订](../../../docs/1031/ABC_INVERSION.md)。最终对照数字以后两份为准。
- [16ch旧路线报告，需回查原始行](../../../docs/105/05_flux_16ch_vae_breakthrough_and_roadmap.md)。

## 12月Decoder polish与VAE9k的终态边界

[`latest_posttrain_20261206.json`](../evidence/latest_posttrain_20261206.json)直接捕获100k父点Decoder arm identity：5,926,659可训参数，`decoder.up_blocks.2/3`与norm/output，B8×accum4，VGG LPIPS，lr1e-5，seed90，SF=.17382337054525954/SHIFT=1.227033472576295；计划10,000步。日志末条是9,150步（seconds11043.48），发布VAE3k/6k/9k而无10k完成合同。VAE9k safetensors文件size334,643,268字节（本次未重新hash大权重）；因此训练为PARTIAL到已观察边界，不能按目录名`decoder_polish_10k`报10k完成。

两轮Qwen mix50@115k都有stock-VAE与VAE9k override的同N200 cross-eval completion；这证明9k VAE被实际加载到指定checkpoint评测，但属于render干预，不能把它的组件比降低解释为UNet学会补笔。Area-matched arm stock→9k总体SSIM .531524→.532460、LPIPS .430855→.434934（更差）、InkIoU .259400→.259495、Frag1.65223→1.46976；Kai9 LPIPS .301734→.306538同样变差，IoU仅.275932→.276317。组件比下降与像素/感知并非一致改善，且没有独立seed/盲评。
