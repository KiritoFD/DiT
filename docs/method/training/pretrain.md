# 预训练、迁移与分阶段适配

本页聚焦“初始化改变了什么”和“改进能归因于什么”。实验身份以实际 spec、resolved config、初始化记录和 completion/checkpoint 标记为准；名字和阶段表只作导航。证据路径相对仓库根。

## 结论

- **VERIFIED（机制）**：安全的 U-Net resume 可恢复 raw 权重、优化器、scheduler、EMA、RNG 和采样位置；跨架构部分迁移则须逐张量分类。迁移表通过只证明权重接线正确，不证明下游适配有效。
- **STRONGLY SUGGESTED（训练收益）**：在114M通用预训练支线上，先混入 Writer 监督、再 Top10 专项适配的 P1/P2 路线，在同一报告里的 val100 及部分离线集合优于直 FT。但 P0 起点是另一数据池的75k替代权重，强 STD 增强被延续，且风格 swap 验收未完成；不能把效益推广到后来的 P125 或 S4。
- **VERIFIED（有限结论）**：P125 后段在目标域的累积曝光远少于其名义总步数所暗示。P1开始提供Top10 Writer监督时 E-G 大幅上升；这支持“Writer条件曝光重要”，不支持“通用预训练已净胜scratch”。
- **NOT TESTED**：匹配数据、模型、评测与算力下的 P0+FT vs scratch；独立未见字净迁移；P125 完整的 A/B/C 比较；实际训练版 P0→S4 部分迁移。

## 名称与继承合同

| 名称 | 实际身份 | 上游及初始化 | 不能混为 |
|---|---|---|---|
| U100 P0 | 114M Deep-Sym4通用预训练链；后续P1/P2研究采用 kxl-100k 池75k EMA替代 | 当时未取得40万图池的P0权重，不能把“40万图池”读成400k optimizer-step checkpoint | 后来的47-writer P125 |
| U100 P1/P2 | P0→Writer-aware 70%通用/null+30% Top10混合10k→Top10专项20k；后者30%同字同书体跨Writer配对采样 | 同一U100起点，续接训练 | P125中的P1/P2 |
| P125 P0–P3 | 47个Writer槽（其中Top10身份映射另行处理），R2×I3 U-Net；P0通用，P1混合，P2 Top10，P3A/B尾段 | P0@50k EMA经P1初始化桥接，随后完整阶段转移 | matrix64 S4/S5；“S5”旧别名 |
| A/B/C | P125谱系后训练LR日程实验 | A从P3A内部20k；B/C从P0@50k；C2续接C1 | 三个完全匹配的同起点对照 |
| K | P3A谱系经ABC中的A续训所得的别名，R2×I3、47 Writer槽 | A最终停于内部step43,429 | matrix64 S4（10×3、R2×I1 scratch）或S5（R3×I1 scratch） |
| S4/S5 matrix64 | Top10、三书体、global batch512、seed90的独立架构试验 | 两臂各自从scratch开始 | K或P125的同名方案 |

## P125及K：运行事实与结论边界

### 47-writer阶段链

配置计划写P0 50k、P1 5k、P2 15k、P3A/B内部20k。救援包中的实际文件揭示：

| 段 | 计划合同 | 完成标记/起点证据 | 可报告事实 |
|---|---|---|---|
| P0 | scratch，R2/I3，47 writer，B512；计划stop 50,000 | completion记 step=51,323、requested=100,000、stopped=true；P1 initialization记 source_step=50,000 | 实际run越过计划点至51,323后停止；P1明确读取p1_init所对应的50k父权重。必须同时记物理终止点和下游分叉点 |
| P1 | 5,000，70/30通用/null与Top10混合 | completion step5,000；initialization转移源step50,000 | 之后P2续接P1 checkpoint；混合监督确实发生 |
| P2 | 15,000，Top10；50/50槽平衡，pair_fraction=.3 | completion step15,000 | P3A/B均从P2@15k分叉 |
| P3A | 内部20,000，纯FM尾段 | completion step20,000 | K的A arm父checkpoint |
| P3B | 同起点和名义弱E-G joint | completion step20,000；历史解析发现E-G参数没进resolved config，运行记录 `eg_skipped=true` | 按纯FM变种报告，不能归为E-G有效实验 |
| A / K | 从P3A内部20k以LR restart延长25k，该run内部目标45k（从内部20k追加25k） | 实际completion step43,429 / requested45,000 / stopped=true；SHA `41e1f501d68ad73ccb653968d48c9039bdcfa25628c0a2e0e907ea1da9519e97` | A未跑到目标45k。K是该实际终点别名 |
| B、C1、C2 | B从P0@50k延至75k；C1 5k Writer-first再C2到75k | 在本救援包和截至已核验证据中，没有可确认完整终点评测链 | NOT VERIFIED为已完成；spec存在不等于run完成 |

该训练线出现过静默失效：旧 `lr_style_representation` / `lr_style_injections` 字段名和配置字段不符，某些P75配置实际回退到style LR `1e-4`。到A/B/C才修复映射，并新增LR restart、optimizer参数组和horizon校验。因此旧P75首点评测的改善是**联合改变**（更多目标域曝光、有效参数组LR和重启日程），不能解释成“只多训5k”。此外，某个早期P3B虽名为EG/joint，实际没有E-G辅助梯度；不能以它支持EG监督。

某次历史P125评测中P0→P1的E-G约53.69→72.22、SSIM约.5573→.5636，P2到SSIM约.5857。该趋势与P1开始目标Writer监督吻合。但val100字符已在Top10，协议不是独立未见字；另一指标CSV的SSIM绝对值更高且有重复/错列问题。需保留serial val100与异实现CSV两种来源，不能挑一者覆盖另一者。

阶段步数也容易误导。文档名中的P2@120k/P3@125k继承早期总步数标签，而实际P125链的阶段内部步数为P0约50k→P1 5k→P2 15k→P3 5k。按有效batch、Top10比例和Writer非空率估算，P1–P3获得的带Writer有效曝光约19.1k equivalent updates；这个估算不是日志逐条抽样计数。故“75k总更新”等于“75k目标书家监督”是错的。

### A/B/C的实际可归因范围

A从P3A续接，P0基点的B和C计划不同；B/C都以P0@50k和目标数据为起点，但C改变阶段式LR（前5k backbone更低、Writer table更高，再回到联合日程）。A首个5k在同一报告val100上相对旧P3A改善约SSIM +.0057、LPIPS -.0050、Ink-IoU +.0104。这是短期联合配方的积极信号，不能证明A已达45k，也不能回答预训练对scratch的净贡献。C对B在起点/总目标曝光上更接近，但两组均缺完整已核验终点时不得写成答案。

## U100通用预训练与Writer适配

U100工具设计中的48M通用链、114M scratch宽模型计划、以及实际P1/P2继承链彼此不同。实际U100 P1/P2研究从114M Deep-Sym4约75k EMA开始；原说明明确未取得所称40万图数据池的P0 checkpoint，因此用kxl-100k数据池75k作替代。

已记录的对照在val100下，20k总目标微调预算：直FT SSIM .5800 vs P1/P2 .5864；30k预算直FT .5829 vs P1/P2 .5908。P1/P2的LPIPS和Ink-IoU亦更好。P2离线eval200fix σ=.65与test200 σ=0分别为另一协议行，不能与内联val100合并。该结果支持这个特定起点/数据/学习率/强STD合同下的分阶段适配，不是对通用预训练的干净净效应估计：对照使用的训练合同、P0池来源、曝光结构并不完全匹配，而且Writer-swap评估当时未完成。

48M generic预训练README所列50k配置和Top10 10k适配属于配置/runner规格；没有completion与独立指标绑定的证据时，不应将它当已验收成功模型。114M队列方案亦不能因queue脚本存在而标为完成。

## S4/S5和P0迁移假结论

- matrix64 S4（正式配置R2×I1）与S5（正式配置R3×I1）各自scratch训50k；S4在4090，S5在旧48节点。旧报告把S5称“Local Attention×Cross-Attention”，但现存matrix64/cold_start编码与当前R3/I1实现的语义不完全一致；不能把R3/I1机械翻成该旧模块名，需当时封存代码确认。两臂都不是P125续训。
- 后来“P0→S4”部分迁移工作实测：主干333/333张量逐字节相同；R2的18/18张量转移；P0 I3专属16张量明确丢弃；目标I1的12张量新初始化；两个Writer表由48行改为11行并单独播种。这是dry-run/迁移测试，状态明确“训练未启动”。
- 所以这份迁移结果**不是**一个已训练的P0→S4实验，不能称它证明通用内容先验迁移改善了S4。matrix64 S4仍是scratch架构对照；K仍是P125的R2×I3 47槽谱系。
- 早期P125文案曾将target称作“Local Attention + Cross-Attention/S5”；实际checkpoint/config为R2×I3，配置优先。它与matrix64 S5的R3×I1不相同。

## 实验结论与下一步最小对照

当前证据可支持“先训练的通用内容表征可能有用”和“目标Writer监督曝光量是强变量”。它不能回答预训练节省多少GPU预算或是否提升独立未见字泛化。下一份研究方案如要下净迁移结论，应保留：

1. 同一目标数据、模型、Writer remap、VAE/latent、STD、sampler和评测身份；
2. `P0+FT_k` 对 `scratch Top10_k` 的等目标Writer曝光比较，并另报等总更新或FLOPs的比较；
3. 按字符来源划分“在Top10见过”与“在所有预训练阶段见过”；
4. 多训练seed以及独立字符簇测试，锁定指标实现、采样种子和checkpoint SHA；
5. 按协议、数据版本和实际resume链记录，不靠checkpoint文件名推断。

上述是后续建议，不是已执行结果；本次文档审计不启动训练。

## 原始证据入口

[P125阶段配置P0](../../../rescue_4090_20261105/small/_rescue_small_20261105/p125_20261030/specs/P0.json)、[P0实际完成记录](../../../rescue_4090_20261105/small/_rescue_small_20261105/p125_20261030/execution/runs/P0/completion.json)、[P1初始化来源记录](../../../rescue_4090_20261105/small/_rescue_small_20261105/p125_20261030/execution/runs/P1/initialization.json)、[P1阶段配置](../../../rescue_4090_20261105/small/_rescue_small_20261105/p125_20261030/specs/P1.json)、[ABC-A配置](../../../rescue_4090_20261105/small/_rescue_small_20261105/abc_20261031/abc_20261031/specs/A.json)、[A实际完成记录](../../../rescue_4090_20261105/small/_rescue_small_20261105/abc_20261031/abc_20261031/execution/runs/A/completion.json)、[P0→S4迁移核对](../../../docs/1031/P0_TO_S4_MIGRATION.md)、[U100 P1/P2结果及合同](../../../ANALYSIS/p1p2_writer_aware_20261025.md)、[S4/S5/K身份配方](../../TRAINING_RECIPES_S4_S5_K.md)。完整已读证据列表和远端设备查询摘录见[迁移与训练工程审计记录](../evidence/transfer_engineering_audit.md)。

如需检查实际训练启动与设备归属，P125原始日志为[serial.log](../../../rescue_4090_20261105/small/_rescue_small_20261105/p125_20261030/serial.log)，matrix64 S4对应[resolved config](../../../assets/remote96_rescue_20261122/report_1123_source/repro/top10/resolved_config.json)与[completion](../../../assets/remote96_rescue_20261122/report_1123_source/repro/top10/completion.json)。
