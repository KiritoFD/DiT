# 下一阶段：先有可分辨的数据和测量，再选结构损失

当前没有证据说明只延长全局训练、放大网络或加粗loss就能修复宋徽宗细笔。证据更直接地指出：一、低支持甚至零支持的writer×script×character格；二、整字生成目标可能改变结构，墨面积匹配也没有保证笔画位置正确；三、同一dev面板被反复使用且没有第二seed/非GT盲评；四、decoded像素、生成latent和源书写本身可分别出错。优先级如下。

## 证据等级

| 主张 | 等级 | 证据/边界 |
|---|---|---|
| full-clean缺少足够的精确写法支持：singleton5,179、80个eval exact-zero分含槽内34/未训槽46；宋徽宗楷9例中8格≤1行、全部9格≤2行，草书槽未训练 | VERIFIED（数据合同层） | 数据表/snapshot；精确格行数不代表独立作品。见[data versions](../../../method/data.md)。 |
| pair110在重复eval200上相parent的SSIM/LPIPS/InkIoU有整体正向paired CI | VERIFIED（固定开发panel效应） | 区间仅字符cluster bootstrap，不含训练seed/作品来源；Huizong21与Kai9相似度指标未同步改善。 |
| whole-glyph topology closure作为强hard supervision有风险 | DISPROVEN/NEGATIVE（raw target版本） | Qwen n1980结构保持4.39%、repair-like .606%；topology-mix Kai9墨量及InkIoU明显低于pair110。只作用于该prompt/model/处理版本。 |
| 墨量匹配Qwen目标可缓解raw topology output抽细 | STRONGLY SUGGESTED（一个固定panel/seed） | 10例binary area screen plus separate 5k arm；area-mix Kai9软墨约.911、IoU.276，高于raw topology mix .720/.251；相pair110 .812/.302，墨量更高并更接近总量比1，IoU仍低。它没有验证局部宽度/拓扑或非GT审美改善。 |
| target-derived pixel/foreground objectives改变目标风险并可与图像观感交易 | VERIFIED（实现机制及已运行specific arms） | alpha2/.5显示增加前景overlap伴SSIM/LPIPS受损；clean57k/PatchGAN出现低墨/碎片，但来源/内容混杂。 |
| 放大生成器或仅换Decoder即可修复潜空间中的缺笔 | NOT TESTED（放大规模） / STRONGLY SUGGESTED（先诊断生成latent） | latent oracle在K样本n100把GT→VAE frag1.029和模型输出2.657区分开；这不代表其它decoder不能修任意错误。 |
| 固定连续性、宽度、曲率/patch算子能提升审美/字形而不伤风格 | HYPOTHESIS | 尚无接受训练/独立holdout证据，固定算子也有target-derived偏差。 |
| mass-ortho或Flow-DPO会提升现有前沿 | NOT TESTED | queue failed/stopped, empty mass run; DPO无偏好manifest/completion/eval。 |

## P0：结果状态与候选身份

1. **逐run双层账本**：canonical run和source evidence关联分开；保留parent sha、data csv hash、VAE scale/shift、sampling与null/dropout、实际硬件和运行时间、completion+eval marker；不同协议单独分frontier。README与实验表不许代替marker。
2. **面积匹配第二臂和raw topology首臂分开**：训练完成的第2臂SHA `20a35348…b2237`，日志/CSV/Eval completion全有，可作复用面板比较；两臂只有一训练seed，Kai9不是盲评。当前两者都不得替代pair110。
3. **数据审计保持已知范围**：full-clean 0 blank/56 high-ink flag不等于验收。v2 48,573行clean来自12 latent shards且gold/silver只是筛选层；是否投入线上训练unknown。clean的unique character值现为2,563个CSV literal values、9,223 cells，需与正文字形规范和OCR/异体问题分开表述；它不是全量4067。

## P1：宋徽宗训练目标逐项拆解

### 真实图像与支持表

对持/樂/穡/紈/荷/藏/調/輶/駭每个character，保留source grayscale、早期Klein、current full-clean target、restored_v2 candidate和STD，逐图绑定img_id/源作品/Unicode literal/图像hash/VAE合同。标注笔画位置、起收笔、跨字牵丝、合法异体、缺笔和疑似重绘；盲评至少两位评审。Poster中的原图/候选不做裁剪配准；统一画布只为展示。

面积匹配筛查的10个样本在area_match vs raw Qwen target图中墨面积更接近，但示例「論」「覆」均为模型重绘字形，面积相等会把错误笔画加粗。后续只做固定target选择/人审证据；不自动构造训练目标。

### 分组评测和因果对照

- Kai9、Cursive12、全21各自显示逐字指标。草书是untrained writer×script slot，不用于诊断同槽未见字算法；高/低支持各分层。
- 当前eval200重用，不做最终验收。冻结一份来源隔离/作品隔离panel以及独立字格；至少第二训练seed和多固定noise以拆开训练与采样随机性。
- raw topology与area-matched已用相同pair110@110k parent、5k时长、eval CSV/noise/VAE cross-overlay；train CSV/latent目录不同，area target逐字由Qwen output面积匹配产生。这组只支持单seed开发面板上的指标交易：area arm的Kai9 IoU上升、墨量更接近总量比1、Frag下降，SSIM更低而LPIPS仅轻微降低；Frag下降仍可能包含漏笔或粘连，不能说area候选整体胜出或比baseline更美。
- 视图报告SSIM/LPIPS、ink IoU、strict skeleton IoU和tol-F1分别测；人工断笔/误连标签；墨量宽度分位；near-blank、missing/merged部件。Frac/component ratio单独不接受。

## P2：以正确字格支持为起点的监督策略

先按real data可用性和书家/书体划分：正楷少支持槽可引入同writer多作品合格写法，行书需保留合法异体；草书writer-script未训时先定义可评测目标和可得数据，不把从楷书/其他作者借字直接当目标书家真迹。只有无法收集真实多写法时，才研究带逐行source model/seed/prompt/provenance的synthetic views；每个candidate先行级审核，训练只选通过的tile。

无训练成本探针先校验标准Glyph/STD和GT的极性、bbox、VAE round-trip与latent尺度；同条件paired data中再对照无新增loss、pair-sampling-only、pair+DeltaV、Writer-only adapter，各一主要变量。现有`std_envelope_pair`和multi-target arms不可再被称单因果Δv结果；如复试须重开pair-only隔离臂。

## P3：不依赖额外评价网络的局部视觉监督

固定数学operator优先：双向距离变换skeleton loss、切向导数沿局部笔画连贯、宽度分位/距离半径、曲率、固定小波频谱、固定patch-feature SWD。所有都需显式说明loss是GT-derived还是inference-available STD-derived：前者会选择性重加权多模态GT风险，后者可能保留population minimizer但缺少writer-specific ground truth。做GT/合法异体扰动sanity checking，验证：增加目标断笔处的loss方向正确、错连/整字缺失不会被reward、墨量守护、梯度可达且不与FM噪声端冲突。

不要默认训练OCR/新评价网络；OCR只作可读标签候选，草书不作为OCR筛选。多尺度/low-t像素Loss优先测小单变量短臂的多维Pareto而非一条叠损loss。

## 推荐的决策门和不应重复的臂

1. **先停止**若局部面积/InkIoU提升同时有strokes错误、LPIPS/SSIM显著受损或OCR/盲读下降；Frag降低不能救活候选。
2. **暂不repeat raw topology whole-image targets**：n1980筛查强负面且首轮mix50 Kai9退化。**area-match仅保留为经人工复核后的候选，不当成已通过修复**；面积标定会变宽、可放大错误拓扑。
3. **不原样重复clean57k 57k更新**：115k错误分布已有总体ink/frag退化，并已有证据restoration_v2 21%–28%减墨。先做target source gate，再谈loss。
4. **不以train more alone修低支持slot**；pair110已经运行多轮并在Huizong21没有同步优势，低支持与零support另作目标。
5. **不把mass-ortho、DPO、lpips aesthetic arm当已完成**；先检查manifest、稳定偏好评审、complete marker。sharpen arms需要parent+data+loss orthogonalization与no-supervision control匹配。

建议下一阶段候选升为default时使用以下接受门（这是未来建议，不追溯宣称历史已按此验收）：真实final checkpoint SHA与completion，固定model/data/VAE合约，盲测与独立source/character holdout，≥2训练seed；报告内容/写家/structure/pixel/ink/成本多轴无硬伤。目前尚无满足这套建议接受门的新checkpoint证据。

## Source hierarchy

- `E1` checkpoint SHA/atomic `.pt.done`/resolved config/train log/complete marker。
- `E2` per-image eval CSV, paired-bootstrap JSON, dataset manifest/data SHA。
- `E3` actual trainer/evaluator code for formulas and gradients。
- `E4` dated experiment report, verified Poster/visual review。
- `E5` README/plan/snapshot/queue request only。
- `E6` mechanistic inference or proposed research idea.

最新两轮Run原始来源快照：[training/eval checkpoint/CSV SHA and subgroup rows](../evidence/latest_posttrain_20261206.json)。Huizong原始诊断/Poster见[metrics](../../../125/assets/metrics)和[Qwen report](../../../125/07_QWEN21_REPAIR_SCREEN_20261206.md)。
