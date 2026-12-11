# 实验总账：规范运行表与证据关联表

主表[`experiment_ledger.csv`](experiment_ledger.csv)记录规范化run identities；[`source_links.csv`](source_links.csv)逐行链接499历史注册、344 config snapshots、616 eval points、278 heterogeneous eval records和 run evidence；[`evaluation_observations.csv`](evaluation_observations.csv)保留逐protocol评测。source rows不是独立训练数量。

## 来源覆盖与粒度

| 原始来源 | 条数 | 规范处理 | 边界 |
|---|---:|---|---|
| [all_runs_20261005.csv](../../../experiments/all_runs_20261005.csv) | 499 | 499原始注册都保留各自run_id。496行带timestamp，3行无timestamp；16组/assets_results路径别名是未验证候选，不影响主表每ID保留。 | 主表按每个run_id保留；alias映射单列未解析，不按路径名静默merge。checkpoint/eval counts不是terminal proof。 |
| [points_all.csv](../../../../assets/ledger/points_all.csv) | 616 | 每个原始评测点都有source-link和evaluation observation；run_key×timestamp能识别60条实例轨迹。 | 21个时间戳实例不在499 run目录索引，建立`eval-instance:`占位主键并标运行身份/完成状态UNKNOWN，绝不按同名强合并。 |
| [runs_all.csv](../../../../assets/ledger/runs_all.csv) | 36 | 作为摘要的source attachment；若有精确run_key/instance关系则连已有run。 | 不能把summary key另算独立训练。 |
| [registry/runs.csv](../../../../assets/registry/runs.csv) | 38 | 保留旧registry status/source rows。 | `keep/archived`不等同completion，也不保证本地checkpoint仍存在。 |
| [all_experiments_eval.json](../../../../tools/all_experiments_eval.json) | 278 | 每行保留为异构评价source; 如缺全局checkpoint/run身份不强行合并。 | 同名实验的指标可来自不同模型、协议、数据或图像生成版本。 |
| `resolved_config.json` checkout snapshots | 344 | 每份配置都有来源关联；仅按精确路径、timestamp+原目录或completion明确path连到已有run。 | 复制配置/spec/plan不是新run；basename相似本身不是关联依据。 |
| P125 / ABC / matrix64 / Top8 / Dec专项 | 多来源 | 完成、部分与计划臂按现存identity、结果及run marker建立独立ID；无独立checkpoint或完成证据则用unresolved arm/proposal ID。 | 查看每个row的`status_basis`、`evidence_grade`及`unresolved_reason`。 |

最新一次成功的重建输出：主表897行、source_links 2,514行、evaluation_observations 638行。主表包含496个按registration path保留的历史run实例ID、3个无时间戳source ID、308个另有dated runtime config/log但与旧499表未精确绑定的运行候选、60个历史metrics instance（39条对回499登记、21条以unresolved eval-instance保留）、12个matrix64有结果无checkpoint/训练terminal的评测快照以及独立研究臂。ID唯一，但行语义包括run、arm、eval-only observer和候选多种粒度；897不是独立完成训练数。

`source_links`对原499行、344份resolved config、616个points、278异构评测、38个model registry、36个summary及新增completion/spec/log逐条保留关联规则和置信度；copy/config/report不靠basename合成新run。`evaluation_observations`保留616个旧测点和22条S/J/近期专项观察。精确link或status均不能用run名替代checkpoint/runtime contract。详见独立的[ledger audit](../../../method/evidence/ledger_audit.md)。
## 状态和证据等级

- `COMPLETED`：训练completion和必要评测complete/身份均有证据；report-only的最终状态另需注明E4，不能靠旧summary count证明训练及评测闭环。
- `PARTIAL`：有实际checkpoint/训练或评测记录，但计划目标或必要评测缺失；含运行状态未知的近终点快照时写`RUNNING_AS_OF <timestamp>`或`UNKNOWN`。
- `ABORTED`：已知人为/工程停止且终点未达到；记录planned/requested/actual step。
- `FAILED`：启动或执行失败，例如S2结构loss probe DataLoader错误；不把它写成生成质量负结果。
- `SMOKE_PROFILE`：容量/功能/吞吐检查，不是质量实验。
- `PLANNED` / `QUEUED` / `NOT_STARTED` / `RUNNING` / `SUPERSEDED`分别表示计划、进入队列、明确未启动、带时间戳实跑中、已有后继方案；历史snapshot不会被当成当前状态。

证据级别沿用用户任务书：E1 checkpoint/SHA/resolved config/训练日志；E2原始逐样本CSV/JSON/manifest；E3实际训练/评测代码；E4报告/Poster/人工记录；E5 README/计划/时间快照；E6推测。字段unknown必须在`status_basis`、`limitations`或source crosswalk的`unresolved_reason`说明为什么缺、查了什么。

## 重要运行身份例子

| 运行/身份 | 实际变量与证据 | 状态/结论边界 |
|---|---|---|
| 2026-08 s15/s17/s20 latent FM | 原始resolved config/运行log；s17 log到169,020附近、registry回存checkpoint最大165,000；s15 registry保存到195,000；s20指定同协议Strict面板的最后指标step102,500。 | 8月已经有Flow，而非9月才首次切换；评测口径不同，不把cfg或max_steps写成actual checkpoint。 |
| v10b c41x cos-e final instance | `20260909-193018...`日志含resume自较早checkpoint、模型84.23M trainable/compiled、最后保存390k；原registry里另一instance计划/记录约400k与指标行不可合并。 | 该instance与同系列早期restart分开；按具体log和checkpoint而不是“v10b 410k”别名描述。 |
| S0/S1/S4 Top10 matrix64 | raw result/逐样本/Poster可见，S矩阵合同为50k/100字；正式映射从cold_start/matrix64以及report交叉核。 | 汇总报告和raw样本指标完整可分析；本地没有terminal training log/identity/checkpoint SHA，因此模型训练状态对于主表为PARTIAL、报告结果证据E2/E4，不能冒称逐run completion已审计。 |
| P125 P0/P1/P2/P3A/P3B | 每段training completion与SHA；P0实际51,323停止，P1 init桥接50k；P3B真实`eg_skipped=true`；A停43,429/45k。 | P3B不等于有效E-G实验；ABC不是完整匹配三臂。 |
| Top8 binary 16,228/15槽 | new8 PROVENANCE绑定训练表、VAE合同和映射；rescue report记base20k/30k成绩，但terminal binary completion及本地训练run log不在此树。 | 不是full-clean九槽训练；不得把S4/S5旧文档历史stage步数误当该binary run actual terminal。 |
| V4→V5→full-clean@100k | V4源16,228+121,920 merge，计划config max50k；独立V5快照声明从V4@40,672 resume、V5 `pair_fraction=0`。V5真实completion @60,672 stopped=false，SHA 0a81ac...ce1377，eval CPU n200完成；另有Top8全clean@100k继承链。 | V4配置contract另声明compile=false而spec config compile=true，V4现场编译状态UNKNOWN；V4指标沿snapshot中V4@40,672而非V5 run的step。V5终点训练/评测由snapshot completion + marker SHA与eval-complete证据绑定。 |
| `S4_top8_flux_full_100k` | 3090、9槽full-clean、S4、seed90、B512、LR6e-5、EMA；100k checkpoint SHA `5473c2...c4e0`；从full-clean新主线训练。 | 与S4 binary/V4/V5分别保留独立运行/数据身份；该父点随后分叉sampling/foreground/std envelope臂。 |
| sqrt-support control / sqrt 103k | 同100k parent各3k、3090、eval200 reused N=200；两臂评测结束。 | 六项CI全跨0；不支持采样优势也不支持等效。 |
| foreground α2/α.5 @103k | parent/control/treatment来源CSV和SHA在结果JSON；目标派生权重；N200 cluster bootstrap。 | InkIoU/骨架上升而SSIM、LPIPS及质量保护门失败，candidate未接受。 |
| `std_envelope` / `std_envelope_pair` @110k | 同100k父状态的两臂，实际训练10k与103/110k eval；第二臂一起改变pair sampling和Δv。 | pair110在复用eval200改善多个均值，但不是独立测试、无第二seed；机制不能拆为单因果。 |
| decoder polish VAE9k / mass-ortho / Flow-DPO | latest local identity and metrics log show decoder polish VAE weights at step9150; training config planned10k. It is a decoder checkpoint source for cross-VAE arms, but no terminal arm completion/eval acceptance bound. Mass-ortho has spec/profile only; DPO excluded from queue. | Decoder arm PARTIAL, VAE asset/step explicit; mass_ortho PLANNED; Flow-DPO NOT_STARTED. No quality winner inferred. |
| clean57k / PatchGAN clean57k | 两个分离run，各自以pair110为父点、clean_v2 57,074行合同，含不同pixel监督/EMA合同；两条115k completion/hash见training summary。 | Training terminal claimed COMPLETE; per-image outputs are not in this checkout, so outcome source grade is E4 report+checkpoint hash. They cannot be merged as one loss ablation. |
| sharp4 FFT/pixel/LPIPS/50k | FFT 5k arm terminal eval summary was reported; Pixel after ReferenceBank key error 111740 resumed and later stopped at113890; LPIPS and 50k arm not launched. | FFT E4 complete report but raw CSV/cpt identity not all local; Pixel ABORTED@113890; LPIPS/50k NOT_STARTED. |
| Qwen topology mix50 与 area-match mix50 | 两个独立126,466行Dataset/latent与115k run，均从pair110@110k分叉并完成112.5k/115k/cross-VAE9k fixed-eval200；不同target/data SHA。 | Raw第一轮Kai9 IoU.2507/softink.7197/Frag2.537；面积匹配第二轮IoU.2759/softink.9112/Frag1.524，仍低于pair110 Kai9 .3016/.8116/2.360。 area match减轻抽细但不证明局部拓扑/审美修复。 | 两者同一个复用eval200，无第二seed和独立holdout；设备字段有硬编码，要读实际queue host。详见E1/E2 snapshot。 |

## 历史字段和重复运行处理

- 499个旧registration ID全部保留；496个包含instance timestamp，3个不含。发现16组`/assets_results/` rescue-path canonical候选，但缺checkpoint/config hash证明，主表ID分开，source table标UNRESOLVED。
- `points_all.csv` 616点 / 60个(run_key,instance)轨迹。39个实例时间戳唯一匹配旧run身份；21个没有旧registration，以eval-instance identity/UNKNOWN status独立保存，不猜数据树或resume父系。
- 344份resolved config全部逐项建立关联；96份路径+时间戳精确命中旧注册，248份在checkout位置与旧cfg引用不等或没有身份锚，保留source snapshot而不算run。
- 278条异构评估、38个registry条目和36个run summary均有行级source row。无法唯一联到checkpoint/run实例的状态保留UNRESOLVED。
- checkpoint/report同一 run-family并不意味着同一run：v10b多restart、v68/v70多instance、P75/P125/K别名、Top8 binary/V4/V5/full-clean必须按具体数据/父点/条件/VAE合同分开。

查看[CSV字段schema](experiment_ledger.csv)、[E1-E6原始来源与计数](../../../method/evidence/ledger_audit.md)及[全历史导航](README.md)。
查看[CSV字段schema](experiment_ledger.csv)、[E1-E6原始来源说明](../../../method/evidence/ledger_audit.md)及[全历史与模型结果导航](README.md)。
