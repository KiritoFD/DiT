# 条件系统：信息存在与模型使用是两件事

## 任务条件

主任务是接收一个推理时可取得的标准字形/STD-soft图、Writer身份和Script类别，生成条件书法图。实验历史曾使用字符ID、实例骨架、标准骨架、STD-soft、Writer/Script ID、局部参考图和潜在连续style representation。每一种表示携带的信息、支持集和推理可用性都不同。

| 条件 | 表示和来源 | 能支持什么 | 常见边界 |
|---|---|---|---|
| Character ID | 离散embedding/table或DINO glyph embedding | 早期3Cond可独立输入Writer/Script/Character；v54+字表路线使用frozen/trainable table作为闭集字符信号 | 早期3Cond class表配合CHAR id；CJK未见Unicode无受训行。literal Unicode、`character_id`和`glyph_id`不是1:1；具体DiT run也有`no_char_cond=True`，不能用model class名字推断实际开关。 |
| Writer ID | 可学习embedding / 独立Writer分支 | 训练中标注的书家类别 | 训练槽映射、null行、标签质量与作品来源影响解释；有输入不代表生成器响应正确。 |
| Script ID | 离散楷/行/隶等映射 | 粗粒度字体/书体分组 | 原始ID可能需remap（例如0/3/4→0/1/2）；错误越界曾触发CUDA assert。 |
| STD glyph / STD-soft | 64×64 1-channel空间条件；早期`std_bbox64`登记约15,000键。Top10 S矩阵strong形变bank；不同阶段还用过Canny/skeleton/latent raster、WT标准字图等。 | 推理时提供Open-set字符空间布局，不必查新char table行；U-Net有独立多尺度STD卷积路径。 | STD只规定书写的规范几何起点，不提供笔顺、真实行草间架或目标writer笔触。2cond数据表`font/script`可能不作latent主干条件；别把CSV字段当模型输入。 |
| STD augmentation | Top10 matrix64的`std_bbox64`软字形加`std_shape_aug=strong` bank；本地重建的bank绑定store index SHA与seed90 | 训练时丰富结构输入，不给推理端额外目标笔迹 | Top8 full-clean V5/S4 spec为fixed STD，不能因model沿用“S4”短名就假定同一strong augmentation。 |
| 实例GT骨架 | 从真迹图提取 | 接近目标图的结构上限探针 | 推理未见字不可获得；GT/STD混用造成条件泄漏和部署域偏移。 |
| Writer×STD局部表示 | Writer向量经过多尺度CNN处理STD特征 | 学习Writer身份与局部几何的交互 | S4是表示+注入联合作用，不是独立交互的全因子证明。 |
| Writer reference / brush特征 | 参考图编码或统计特征 | 在可取得参考时提供连续外观线索 | 需要来源/字符平衡、留出和推理合同，不能与离散ID效果直接比较。 |
| Text / OCR / reference-text | 由文字识别器或文字prompt提供字符token/语义；只在部分外部/原型实验中出现 | 可以做标签/检索辅助，或作为通用生成提示 | 不是该Top8 S4训练/推理的标准输入；草书OCR可靠度低，不能默认作为数据真值或质量评价器。 |
| Pair sampling | Top10 S4 recipe配同字同书体跨Writer sampling `pair_fraction=.3`；Top8 full-clean mainline计划/实际 `pair_fraction=0`，后续std_envelope_pair另设25% pair预算 | 增加同字跨Writer的成对暴露，若共享noise/STD条件还可构造Δv对照 | sampling增加不等于单独有pair loss；Top8 12月pair arm同时改抽样与Δv，不能追溯到Top10或拆因果。 |
| STD shape augmentation | strong形变bank：8 variants×3档，seed90，source-index hash绑定约15k STD key store | 训练中扰动规范字形几何，避免仅照搬单一印刷轮廓 | 只影响训练；不得当成每个full-clean新模型都开了变形。原Top10矩阵的strong增强和Top8 full-clean固定STD不是同一条件合同。 |
| Text / OCR / reference-text | OCR字符串或外部文字模型对标准/生成字的识别 | 作为人审候选、OCR-content eval或外部条件原型可补充内容信息 | 当前Top8 S4不使用text/OCR作为输入或默认损失；草书OCR不是有效truth gate。 |
| Writer references / brush feature | 多张同writer、不同glyph的参考图、Brush/shape特征统计或reference encoder | 理论上可提供连续风格和书写变化，不局限单writer embedding | 早期若干reference/brush项目有切片、probe、短程计划；不因embedding/缓存创建就推断已可靠用于full-clean在线生成。需逐run/评估身份。 |

## S矩阵的条件机制证据

正式50k/val100实验在同Top10合同下对Writer表示与注入做了比较。官方映射：S0=32D向量+全局AdaGN；S1=32D向量+空间AdaGN；S4=Writer向量调制多尺度local CNN所形成的Writer×STD场，再用空间AdaGN。映射由[`cold_start.py`](../../../tools/style_matrix/prepare/cold_start.py)和[`matrix64.py`](../../../tools/style_matrix/prepare/matrix64.py)给出；实际前向路径在[`representations.py`](../../../src/unet/style/representations.py)、[`injections.py`](../../../src/unet/style/injections.py)与[`interface.py`](../../../src/unet/style/interface.py)。

完整旧S矩阵的official short-name mapping为：S0 `(R0,I0)`，S1 `(R0,I1)`，S2 `(R0,I2)`，S3 `(R1,I2)`，S4 `(R2,I1)`，S5 `(R3,I1)`，S6 `(R0,I3)`，S7 `(R3,I3)`，S8 `(R2,I3)`。S9是generation2独立Writer residual branch；S10连续几何输入，S11学习式局部Attention则曾进入后续实现/运行路线。P125报告另把目标叫“S5 LocalAttention×Cross-Attention”，但P125实际spec为47-writer R2×I3，这和matrix64 S5 `(R3,I1)`不是同一实验身份。

| Arm | SSIM↑ | LPIPS↓ | Ink-IoU↑ | Frag | Writer Top1 / margin均值 |
|---|---:|---:|---:|---:|---:|
| S0 | .6027 | .3395 | .2859 | 2.627 | 63% / .0544 |
| S1 | .5866 | .3494 | .2806 | 2.265 | 53% / .0199 |
| S4 | .5988 | .3405 | .2951 | 2.299 | 62% / .0850 |

S1虽Frag较低，笔宽比约1.234且其它外观/身份指标变差；这说明空间调制可能改写墨量或局部风格，低Frag不自动代表拓扑更好。S4是相对折中：在这批100字中比S0 Ink-IoU点估计高，但SSIM略低；配对区间未确证它在多数指标上优于S0。S4局部支路对Writer评测的margin比S0高，但Top1只差1个样本。**这支持“多尺度条件值得测”，不证明存在跨字符、跨作品稳定因果收益。**

S2/S3/S5/S6/S7/S8@50k的同protocol点值也保留：S2(.5949,.3455,.2835,2.489)，S3(.5976,.3426,.2904,2.601)，S5(.5975,.3425,.2851,2.385)，S6(.5980,.3428,.2901,2.399)，S7(.5972,.3431,.2857,2.477)，S8(.6001,.3429,.2837,2.676)，指标顺序均为SSIM/LPIPS/Ink-IoU/Frag。S5 writer Top1 63%、margin .1017，是身份评估器点估计；并未带来更高Ink-IoU或整体像素改善。S8补齐后同样没有超过S0整体，也没有建立DynamicConv净收益。

## 条件操纵的鉴别规则

条件有效性应该通过反事实测量，而不是查看embedding维数或训练loss：固定相同`z_t`、噪声、字形和Script，仅切换correct/wrong/null Writer；分别在不同Flow Matching时间`t`测平均风险和生成响应。历史数学修订账本指出同一噪声下不同真实图会产生不同`z_t`，直接比较两支预测会把内容变化混作Writer效应。可读[理论修订账本](../../math/00_THEORY_REVISION_LEDGER.md)与[条件/迁移预测](../../math/05_PREDICTIONS_AND_FALSIFICATION.md)。

早期条件结论已有修订：骨架分支方差曾报告为Writer向量的38倍，但这只是具体联合LayerNorm的实现诊断；SplitLN提升Writer响应幅度不能独立证明整体生成质量提升。S4等后续实验显示Writer输出可被识别，但留作品评估器和GT自身也有错误率，识别率不是书法审美，也不是独立Writer因果路径的证据。

## 哪些实验不要归为单变量

- v10a、v10b、v13同时改变条件通路、数据和训练配方；不能仅从后期strict分数估计STD单独效应。
- `v24–v45`的GT骨架混合、预测骨架与部署STD不同；此外发现`eval_blend_alpha=.5`泄漏50%标准骨架、部分stage1字符ID固定为0，因此某些旧高分不得按纯预测骨架解释。参见[两阶段复盘](../../../docs/experiments/2026-10-03-twostage-archive.md)。
- K/P125的47槽迁移到Top10、不同remap和专用Writer采样，和10Writer scratch S矩阵不是同一条件合同；有一段名义E-G后训练实际上`eg_skipped=true`，不得把它写作已生效Writer监督。参见[训练配方](../../../docs/TRAINING_RECIPES_S4_S5_K.md)。
- `pair_fraction>0`改变数据抽样和配对暴露。`std_envelope_pair`同时改变配对采样与速度差项，不能把其结果单独归因于Δv损失。
- Top10 canonical S4/S5条件矩阵使用`pair_fraction=.3`及Strong STD形变；Top8 V4运行spec也含`.3`，但V5/full-clean主分支resolved spec设`pair_fraction=0`。2026-12 `std_envelope_pair`是重新加入25%成对采样并叠加Δv辅助损失，不能从Top10 S4解释其收益。
- 文档中S5架构曾随计划版本改名；以正式scratch `cold_start.py`、`matrix64.py`和实际`resolved_config`内的R/I字段为准，旧S5“Local Attention×Cross-Attention”段落仍可指另一映射，不做静默替换。

## 建议与状态

| 研究判断 | 状态 |
|---|---|
| 输入时提供空间字形可把推理条件从有限类别表扩到未见ID | VERIFIED（接口层面）；实际泛化上限依赖训练和数据 |
| 纯全局向量足以表达字形拓扑 | DISFAVORED；早期池化路线有错位/缺部件记录，但不是架构普遍定理 |
| Writer标签的单独输入必然改善风格 | NOT ESTABLISHED；必须同字固定latent做swap/null响应并用来源留出分布评估 |
| 局部Writer×STD表示可能提供全局向量没有的条件交互 | STRONGLY SUGGESTED；S4是一个单seed线索，缺多seed与独立字符验证 |
| 多token、Cross-Attention或DynamicConv天然比向量/AdaGN更强 | NOT SUPPORTED；S矩阵未见统一稳定优势，且编号/表示曾重映射 |

后续的条件实验应保持真实推理接口，先冻结基线并完成同`z_t`反事实。STD几何扰动或warp目前只能写成未验证候选，不能把建议写成已知改进。

## 原始证据与UNKNOWN

- 逐字S/J评估：[S0–S7结果](../../../docs/1028/raw/)、[完整paired指标](../../../docs/1028/metrics/S_full.md)、[独立Writer指标](../../../docs/1028/metrics/writer.md)。
- 实际架构映射：[冷启动矩阵](../../../tools/style_matrix/prepare/cold_start.py)、[64h矩阵计划](../../../tools/style_matrix/prepare/matrix64.py)、[S4/K配方身份](../../../docs/TRAINING_RECIPES_S4_S5_K.md)。
- 条件实现：[表示](../../../src/unet/style/representations.py)、[注入](../../../src/unet/style/injections.py)、[模型接线](../../../src/unet/style/interface.py)。
- [两阶段混条件与评测错误](../../../docs/experiments/2026-10-03-twostage-archive.md)、[理论修订](../../math/00_THEORY_REVISION_LEDGER.md)。

UNKNOWN：没有当前文档范围内的第二训练seed；评测100字不是独立字符全面覆盖；S矩阵原始副本缺PNG与checkpoint实体，最终需要逐run身份/SHA绑定；Writer evaluator来源分层与真实分布误差会限制身份分数解释。
