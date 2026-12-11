# 书法数据：来源、版本、支持与质量

**结论。** 图像行数不是独立作品数，也不等于有效writer×script×character支持。数据名称相近时，必须绑定具体CSV/manifest、图像处理合同、latent/VAE坐标、source ID和评测交叠。旧来源的许可、完整包获取与衍生物再分发许可也要分别核实。

## 现役生成主线

Top8 full-clean记录124,486行、9个训练writer×script槽、4,067个训练Unicode标签、15,499个writer×script×character格，其中5,179格为singleton。固定eval200有80个精确格无支持（34个槽内缺字、46个未训练writer×script槽）、61个格有1–4行、59个格至少5行。行数不等于作品/扫描独立数；当前全量生成日志和逐图专家质量标签并不齐全。

在线生产为full100、Qwen-area115k、pair110三份EMA U-Net Flow Matching checkpoint，使用64×64 STD-soft输入和stock `sd-vae-ft-ema` latent合同（SF `.17382337054525954`、SHIFT `1.227033472576295`）。训练数据的标准库字形和推理补充字形不可混为一谈。部署字形补充见[模型与服务](../deployment/models.md)。

## 数据版本必须分开

| 版本 | 实测规模与合同 | 关键用途/边界 |
|---|---|---|
| 早期Top10 mid-clean | 26,002原图行；增强表77,823/129,445行；10书家、3书体 | `exp-std/csv/train.csv`含18,654精确格、1,274 singleton；与canonical S矩阵23,485行不等同。 |
| Canonical Top10/S-J矩阵 | 23,485行，10书家/3书体；STD `std_bbox64`约15,000键 | S0/S1/S4同数据条件矩阵，详见[条件机制](models/conditioning.md)和[结果表](research/results.md)。 |
| Top8 raw selection | 历史汇总选图16,437；new8 raw manifest16,428 | 来源计数与选择阶段不同，不能用一个数覆盖另一个。 |
| Top8 binary S4 | 16,228行、3,866 literal字符、15个实际writer×script槽、12,361格、9,573 singleton | 宋徽宗楷/草按`train_binary.csv`逐行是760/1,139；别用前一raw表769/1,151。表SHA为`669c22077b48f4aabc6e17cf4188ded6c274fb27fa472eef999d0daffddc81bd`。binary支持宋徽宗草书。 |
| V4 merged | 138,148行=16,228 FLUX +121,920 new | 9个active sampling槽；另7个非目标草书槽权重为0。identity与config compile字段存在历史冲突，需绑定实跑身份。 |
| V5/full-clean | 124,486行；new113,272、flux11,214；9槽、4,067字符、15,499格、5,179 singleton | 256×256 Klein目标，13 latent shards，SF/SHIFT如上。`new/flux` cohort名不证明每张图的实际重绘来源。 |
| pure-clean | 68,384行=57,170 Klein +11,214 early FLUX | 3,693字符、12,582格、5,818 singleton；不是full-clean随机子集，比较不能只归因样本数量。 |
| v2 audited clean | 48,573行（Gold1,199+Silver47,374）；2,563 `character`与2,563 `character_literal`；9槽、9,223格、3,402 singleton | manifest82,768,248B，SHA `8846f56b4479310823584b8327bf3b9a813575f9cbc0923cdca4be67386f6231`。Full-clean 4,067字符不能转写到这个子集。 |
| v2 clean57k | 57,074训练行（clean+ProvOnly） | 宋徽宗楷12.5%、怀素草12.5%、其他7槽75%；独立后训练数据，不等于48,573 audited clean，具体结果见[后训练结果](research/results.md)。 |

2026-11选择阶段记录raw selection16,437张、new8 manifest16,428行（strict13,109 + extra cursive3,319，3,885个`n_chars`）；来源明细为MCCD11,593/HCSU-Wild4,028/Bei449/Tie358和2个OOV drop。16,437 selection与16,228 binary训练表相差209：200个ID用于固定test，剩余9行在现存摘要里去向UNKNOWN。另一个new8 manifest有16,428行，不能将它与selection或binary表当作同一清单，也不能从总差额推断过滤原因或图像故障。

Binary的15槽含宋徽宗草书；full-clean的9槽包括怀素草，却无宋徽宗草书。binary不能给full-clean补写训练支持。

## 来源、许可与可获取性

| 来源 | 仓库观察 | 外部获取/许可边界 |
|---|---|---|
| MCCD/MCCD-Calligrapher | 官方描述约33万 isolated-character图。项目历史有329,715池；当前统一清洗源计数来自本机manifest | 官方包加密，要求申请与法律承诺后获密码；注明CC BY-NC-ND 4.0非商业研究。现有子集可读不证明未来用户有全量下载或再分发权。 |
| HCSU v1.0/v1.1 | 公布39,307图：Wild32,287/Bei3,240/Tie3,780，49书家；V1.1更新7,020条Bei/Tie metadata | 数据本体CC BY-NC 4.0，代码Apache-2.0；Wild需联系获取，Bei/Tie密码见卡片。Viewer转换行数不代表原始图片数。 |
| 字帖/拓片混合池 `jdj_v4_clean` | 3090 P0记录113,272个`new` cohort行 | 扫描/出版社/作品授权与项目内读取权不是同一证据，本仓库法律批准文件未逐份核验。 |
| FLUX/Klein/Qwen生成图 | V5及后续保留源cohort和若干pipeline输出 | 属于模型生成衍生物，不等于独立作品。某些版本缺逐图生成journal，不能依据cohort名推定生成器/来源。 |

仓库尚未确认逐项目下载批准、签署的法律承诺与衍生物再分发权限。每个来源继续标注UNKNOWN，直至有对应文件证据。

## 质量、支持与标签边界

- 自动检测full-clean空白0、`ink_ratio>0.45`高墨候选56，只能支持这些规则下的计数，不能代表每图专家审阅。
- **全量坏图数未知。** full-clean的高墨56行（0.045%）仅为人工复查候选，不能把`124,486−56`解释为已验收图数。另一组只读启发式记录25个孔洞坍缩候选、1,628个外溢/方差候选（flux734/11,214=6.55%，new894/113,272=.79%）、4,957个繁简STD候选；三类旗标彼此可重叠，均不是人工缺陷标签。4090本地未找到把每行和这次完整输出绑定的生成journal/per-row quality audit，所以剩余差图数保持UNKNOWN。
- eval200单项GT极性敏感性说明指标诊断必须看原图：欧阳询楷“乘”`img204638`是黑底白字。官方原始Ink-IoU control .0591、alpha2 .0697；只翻转该一行的冻结sidecar后分别为.3536和.3878。原图、官方CSV和训练目标未改，这个sidecar不定义全局极性，也没有消除alpha2整体SSIM/LPIPS退化。
- 标签字面审计：`img381561`原始灰度可读“託”、`img404857`可读“務”，但CSV literal是简体“托/务”。旧次级OCR流程先OpenCC T2S，再比对，故归一化后匹配不能证明Unicode字面一致。标签合同未决定前保留raw OCR、CSV literal与获准normalization三列，禁止静默改字/删行。full-clean缺该批生成journal，历史其他Klein cohort不能伪装成该输出来源。
- 144行CPU OCR pilot覆盖八个非草书训练槽并富集低输入墨量行，720个灰度/Otsu视图耗时757.6秒。144目标行105 literal agreement、18 disagreement、21低置信；low-ink富集14行中0个高置信匹配。该集合不是随机样本，不能推全数据错误率；OCR只作人工复查队列，草书不作OCR门控。
- v2机器检查覆盖48,573目标图/latent路径、12 shards、64例GPU编解码抽检；Gold/Silver是带来源风险门的候选分层，不是书法专家真值。
- 训练支持需要同时看槽/字格和源写法：Top8 binary实际15个writer×script槽，full-clean只有9槽且不含宋徽宗草书；不能把binary的slot support外推到full-clean。full-clean sqrt-support采样pilot中，singleton抽样占比由约9.0%升至18.3%；这是固定版本和采样设计的读数，不意味着新增独立写法或质量泛化已验证。该pilot的matched结果见[结果表](research/results.md)和原始[试验记录](../../docs/1201/SUPPORT_SAMPLING_PILOT.md)。
- 近重复需按作品与合法异体复核。v2登记14,851个候选组、29,792行，未自动排除；旧flux 11,214行缺作品ID留在Bronze。不同扫描、裁切、重描不等于字节级重复。
- KleIn/FLUX/Qwen重描可能平滑、减墨、造孔或改拓扑。clean57k训练曾忠实拟合减墨/孔洞目标后降低整体墨量、提高Frag；这是该目标版本的负面结果，不可推广到全部重绘方法。
- Qwen拓扑闭合宋徽宗楷1,980张输出中retention均值0.2458、结构保持4.4%、repair-like0.6%；不支持整图无损自动修复。
- 面积匹配只校准目标二值墨量，不保证局部笔画位置/端点/拓扑正确；全字修复screen的结构保持与repair-like仍低。数字和协议见[结果分析](research/results.md)。
- OCR适用于易读书体候选筛查；草书不依赖OCR判真。literal Unicode、OpenCC值、`character_id`和`glyph_id`不同语义，繁简/异体不得静默规范化。
- 数据记录ID与eval200重叠为0，不等于作品级train/test隔离；未知source work保留UNKNOWN。

## 实验应如何使用这些数据

固定checkpoint比较支持度时，按精确`writer×script×literal character`格统计，另报告独立书家槽、作品来源和重复分布。数据行/格数不是审美质量的替代指标。清洗或latent重编码前先绑定CSV行ID、image hash、VAE scale/shift、STD字面键和原始极性。

未来数据实验优先采用来源留出与多seed；记录训练集、clean审核集、评测图像的不同身份。不得将不同数据版本或latent合同下的SSIM/Ink-IoU合成单一冠军，也不得将训练计划和历史RUNNING快照写作实跑结果。

若FM用target-derived mask权重`W(X,Q)`，会改变条件风险中不同目标样本的权重；若权重只依赖推理时可见条件`W(Q)`并在该条件内归一，平方风险的population条件最优velocity可保持不变，但有限数据、优化和采样轨迹仍可能变化。同一噪声下writer间velocity差本身不识别writer的因果效应；OT coupling不保证轨迹不交叉；warp、4D坐标和perturbed STD仍是未验证假设。相关推导和证据边界见[训练目标](research/objectives.md)与[研究路线](research/future_directions.md)。

### 迁移和支持度建议

- checkpoint、训练CSV、source ID、图像SHA、VAE与latent shard应形成可追溯身份链。仅按basename拼表可能把不同阶段同名数据错误合并。
- 对低支持writer×script×character做补数前，先分别检查格计数、作品/source group独立性、图像差异和合法异体，再决定是采样问题、真缺样还是label/source问题。
- 增加数据量应报告新增独立作品/字格/书写风格，不把同图多目标、增强副本或生成重绘等价成等量真实样本。
- source/license未知、作品ID缺失或作者/标签不确定的旧数据显式保留来源限制。来源数据备份不代表项目有上游再分发许可。

## 证据入口

- 原始来源/评测记录见[数据/评测审计](evidence/data_evaluation_audit.md)及其链接的manifest、audit和原始报告；本页替代此前分散的sources/versions/quality摘要。
- [manifest来源审计](../data/01_P0_PROVENANCE_AUDIT.md)、[v2交付](../data/09_V2_FINAL_DELIVERY.md)。
- [3090全量去重书法备份验收](../deployment/data_backup.md)记录393,486 source行至341,606唯一PNG的可逆映射与全量SHA结果；这只证明传输副本身份，不证明清洗质量。
- [长期资产账本](../../Data.md)和[磁盘/清理manifest](../../Disk.md)记录机器路径与迁移状态。
