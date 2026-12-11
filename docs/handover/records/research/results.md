# 实验结果、归因边界与分协议前沿

同一CSV/mask/eval参数是数值可比的必要条件，不是审美质量或数据/训练因果归因充分条件。开发面板已反复用于调参、没有第二训练seed和独立来源holdout时，描述为development tradeoff，不称accepted/best test model。E1=checkpoint/config/log marker；E2=机器CSV/JSON/manifest；E3=代码定义；E4=带来源报告/Poster；E5=README/计划；E6=推断。

## 可匹配范围内的局部Pareto

| 子问题 | 候选与数值 | 维度间tradeoff | 可比边界/证据 |
|---|---|---|---|
| Top10 matrix64 S条件结构 | 同Top10 data/单seed/50k/val100：S0 SSIM.6027 LPIPS.3395 IoU.2859 Frag2.627; S4 .5988/.3405/.2951/2.299。Tol2 skeleton F1 S0.192/S4.196。 | S0全图/感知点值好；S4重墨区域IoU和tol-F1点值好。S4−S0多数paired CI跨0。 | 仅matrix64协议；100个评测字，分机器执行，无第二seed。E2 [`S_full`](../../../1028/metrics/S_full.md),[`writer`](../../../1028/metrics/writer.md)。 |
| Top10 J Decoder目标 | heldout187/短训5k: J0 .6149/.3220/.3437/Frag2.397; J2 .6198/.3150/.3447/2.236。 | Decoder可改善感知但Writer/Skeleton没稳定提高。 | 训练stage短、筛选panel；不可外推Top8，也不可把no-op D1b算decoder结果。E2 [J raw](../../../1028/raw/J2/result.json)。 |
| Top8 full-clean pair110 | parent100k同一开发eval200@110k：`.530800 SSIM/.430544 LPIPS/.263299 InkIoU/.017452 SkelIoU/1.9113 Frag/.8896 ink ratio` | 字符cluster CI支持SSIM/LPIPS/IoU方向；Skel和Frag CI跨零。 | arm同时加pair sample和DeltaV；无test holdout/第二seed。pair110仅整体开发基线。E1+E2，[metrics/identity](../../../125/04_PROVENANCE.md)。 |

## 2026-12研究臂（含完成、部分与未启动状态）

下列紧凑六值按 `SSIM / LPIPS / Ink-IoU / strict Skel-IoU / Frag / soft-ink ratio` 排列；Frag不是越低越好，soft-ink ratio以1为总墨量参考。

| Arm | 父点、数据、目标 | 结果 | 结论级别 |
|---|---|---|---|
| sqrt-support | full-clean@100k→103k，两臂各3k，同eval200/3090 CPU。 | sqrt−control InkIoU −.00076 [−.00550,+.00360], Skel −.00005 [−.00072,+.00059], component ratio +.107 [−.108,+.342]；六主指标CI全跨0。 | 未证明优势/等效；短程单seed。E2 [`pilot results`](../../../1201/support_sampling_pilot_results_20261202.json)。 |
| foreground-alpha2 | same 100k parent, 3k matched, target-occupancy alpha2。 | dSSIM −.03979; dLPIPS +.01709; dInkIoU +.04665; dSkelIoU +.00124; softink +.42245。 | 增墨/IoU与SSIM、LPIPS tradeoff，accepted=false。E2 [`current report`](../../../../assets/posttrain_1203/current_result_report.json)。 |
| foreground-alpha.5 | same parent; weaker target-derived weight; reused eval200. | dSSIM −.01269 [−.01525,−.01024]; LPIPS+.00523[+.00320,+.00728]; IoU+.02092[+.01605,+.02616]; ink .898→1.043。 | Decision inconclusive; accepted=false。目标风险变化仍过像素guard。E2 [`results alpha05`](../../../../assets/posttrain_1203/results_alpha05.json)。 |
| std_envelope | 100k→110k, W(STD), full-clean。 | SSIM .525069→.524518; IoU .253640→.258239; Frag2.100→1.879; ink.9004→.9166; paired SSIM/LPIPS/IoU差CI跨0。 | 墨量/分量趋势线索，没有稳健图像/拓扑净收益。E1/E2 [`ledger run report`](../../../125/01_STATUS_AND_RESULTS.md)。 |
| std_envelope_pair (pair110) | 100k→110k; 25% crosswriter same-char/script pair sampling plus DeltaV gradient约25%。 | N200: SSIM .530800 LPIPS .430544 IoU .263299 Skel .017452 Frag1.911 Ink.8896；CI相parent前三项方向正。 | 联合干预；不是DeltaV消融；Kai9不共享整体收益。没有独立测试/第二seed。E1+E2。 |
| clean57k HZ-cur | pair110 parent;57,074 clean+provenance rows,12,393 re-encoded;全模型5k;目标writer占比。 | dInkIoU−.01824 CI[−.02763,−.00925]; dFrag+2.108 [+1.076,+3.469]; dink−.0883[−.1193,−.0592]；整体SSIM近持平。 | accepted=false。仍源+采样+loss多变；恢复图目标抽细/孔洞是强混杂。E1/E2 [`CSV/bootstrap`](../../../125/assets/clean57k_eval/paired_bootstrap_115k_vs_pair110.json)。 |
| PatchGAN+LPIPS clean57k | 同pair110→115k但重加adversarial/perceptual+overink；不是上一行同臂。 | test200@115k SSIM.5303 LPIPS.4298 InkIoU.2445 Frag4.995 softink.7941；VAE9k render SSIM.5319但LPIPS.4317。 | 数据与目标仍混杂；结果偏碎/欠墨，不能说GAN本身导致。checkpoint SHA `6a90bbc…9d76a40`。E4日期快照；完整per-image 115k CSV当前未本地同步，不能形成clean57k单臂严格前沿。 |
| sharp4 FFT | pair110@110k→115k full-model highfreq weighted FM。 | Train/eval complete in dated queue;训练5000步67.6min约1.234step/s。现本地缺最终full eval逐图表，未独立accept。 | COMPLETED arm但其质量当前UNKNOWN/UNVERIFIED，保留partial poster only。E4 [`sharp status`](../../../125/06_SHARP_4ARM_QUEUE_20261206.md)。 |
| sharp4 Pixel local | 原full-clean pair110 low-t pixel arm。 | 首次cache KeyError@111740；修复后继续并于11:46 CST stop@113890。 | ABORTED/partial，非111740终点；无115k正式eval。其余LPIPS/50k臂queue未启动。E4最新[`training.md`](../../../../training.md)。 |
| Decoder polish 100k fixed-generator | U-Net@100k固定；decoder tail训练identity声称10k，Qwen rounds later cross-useVAE9k | 12/6远端read-only：identity记录10,000-step计划、B8×accum4；metrics JSONL last step9,150；发布VAE 3k/6k/9k目录；21:57只读capture没有10k completion/contract marker，非12/7实时状态。交叉VAE N200 eval完成，与base generator输出分开身份。 | Decoder arm PARTIAL at last log snapshot; 9k artifact真实存在，但交叉render eval不补齐训练终态/accepted 10k。E1/E2 latest remote source bundle。 |
| Mass-Ortho mid | `spec/config`方案为S4@100k low/mid-t proxy gradient | 12/5初queue的import故障后来已修复并重拉；12/6证据记Decoder日志末9150、VAE9k已发布，而Mass目录为空无config/completion/eval。队列的人工停止原因见日期报告；本地完整终态capture未包含该queue_status字段，故不以空目录证明全部历史都未尝试 | 按现存证据列NOT_STARTED/NOT VERIFIED；没有训练或评测结果可报告。E1/E2目录capture，停止原因仅E4日期报告。 |
| Huizong whole-image Qwen target screening | full-clean全部1980 Kai GT，Qwen2.1 Turbo,8step,seed90。 | ink retention .24575; structure preserved4.394%; repair-like .606%; accepted0。 | raw整图重绘不是无损局部修复。E2 [`summary`](../../../125/assets/qwen21_topology_full/summary.json)+[poster](../../../125/assets/qwen21_topology_full/poster_top30.png)。 |
| **Raw topology mix50** (round1) | 25%原GT+25%raw topology Qwen+50%其他槽；pair110@110k→115k；pair=0, local pixel。CKPT SHA `1d4daf7f…23710d`。 | Global .534972/.430029/.251826/.016836/Frag1.912/ink.8462；Kai9 .643422/.302784/.250719/.028241/2.537/.71969；VAE9k Kai9 Frag2.237但IoU/ink不变。 | Kai9对pair110墨量/IoU退化；原始目标不取代pair110。E1+E2 [two-round remote-eval snapshot](../evidence/latest_posttrain_20261206.json)。 |
| **Area-matched mix50** (round2) | 新建独立data/latent；逐Qwen图作0–12px binary area dilation to target ink area；25%原GT+25%校准目标+50%8槽replay；same pair110@110k→115k，5k，pair=0, local pixel，lr1e−5。completion step115000/requested115000, stopped=false, 3206s；CKPT SHA `20a35348…b2237`, size1851282428, `.pt.done` size/SHA一致。 | Overall N=200 .531524/.430855/.259400/.017044/Frag1.652/.89126；VAE9k .532460/.434934/.259495/.016406/1.46976/.89258。Kai9 N=9 .633300/.301734/.275932/.030121/1.52403/.91118；VAE9k .633422/.306538/.276317/.029499/1.24554/.91129。 | Area-target vs raw-target Kai9均值dSSIM−.01012,dLPIPS−.00105,dIoU+.02521,dSkel+.00188,dFrag−1.01293,dInk+.19149。两个single-seed臂的训练目标不同，未提供新paired CI或独立测试。**Vs pair110@110k同idx N=9** area arm dSSIM−.01911,dLPIPS+.01672,dIoU−.02563,dSkel−.00226,dFrag−.83637,dInk+.09963：像素/Ink IoU未优于baseline，Frag虽低不能区分连笔还是误连。面积校准相raw target缓解了欠墨，尚未证正确拓扑或审美改善。VAE9k是单独render override，不是新UNet。 E1+E2; complete, checkpoint marker, identity, evaluation and all 21 paired rows/CSV hashes in [read-only capture](../evidence/latest_posttrain_20261206.json)。 |
| CV micro-bridge | 10 selected current Kai GT, heuristic Hermite bridge allowed only darkening. | 10/10 component count down; Frag1→.742, mean changed pixels.954%, InkIoU .949; merged components mean1.4. | screen候选，T junction潜在错接，需要人审，不自动进入train。E2 [`summary`](../../../125/assets/cv_bridge_10/summary.json)。 |

## 21格Huizong/support结果

固定21-item table由Kai9/Cursive12组成。Kai9支持数以[`sharp_partial_huizong_kai9.json`](../../../125/assets/sharp4_partial/sharp_partial_huizong_kai9.json)为准；旧报告“8/9≤2”漏计了一项，实际是8/9≤1、9/9≤2。Kai9支持为1/1/0/0/1/1/1/0/2，8/9≤1、9/9≤2；all 12 cursive属于full-clean未训练slot。pair110−100k全21 dSSIM +.000081, dLPIPS +.002472 (worse), dInkIoU −.006266, dSkel −.001247；六CI全跨零。Kai9 pair110−100k dSSIM +.000744,dLPIPS+.000619,dInkIoU+.000296,dSkel−.001209；CI跨零。不可因全局eval200的pair110有正向点估计/CI就说Huizong有获益。原表 [huizong per-image](../../../125/assets/metrics/huizong_per_image_20261205.csv),[summary](../../../125/assets/metrics/huizong_summary_20261205.json),[bootstrap](../../../125/assets/metrics/paired_bootstrap_exploratory_20261205.json)。

P0 proxy gate使用非随机train9及同一21个eval records，proxy标签复用SSIM/Ink-IoU；所报草书rank AUC反映该代理标签的排序一致性，而不是新增人工偏好。它不是human quality评估、不独立于原指标；`gate_pass=true`只授权后续短screen，非审美改善结论。`docs/125/assets/metrics/p0_offline_gate_20261205.json`。

## Pareto比较规则

严谨frontier首先分协议：Top10 matrix64、Top10 J、Top8 full-clean eval200、synthetic-target arms、decoder cross-render各自独立。每个候选行按pixel/perceptual(SSIM/LPIPS)、content/readability(OCR/人工字形)、geometry(IoU/tol-Skel/断笔/粘连/width)、writer/stylistic identity(source-heldout)、generalization(char/source holdout)、cost(params/memory/speed)分列。任何轴未评就标UNKNOWN，不能移入frontier。现有数值没有独立source holdout、非GT偏好评价、seed方差，因此没有可核验的current model winner跨维Pareto声明。pair110当前只是开发baseline。

## 失败实验卡片

| 假设 | 操作/观察 | 根因与可追复证据 | 是否值得复试 |
|---|---|---|---|
| GT前景加权会修断笔 | alpha2/.5提升mask overlap但SSIM/LPIPS恶化、墨量上升。 | `W(X)`重加GT ink像素贡献，改变条件risk；[`foreground report`](../../../122/06_FOREGROUND_FM_RESULTS_20261203.md)。 | 原样强度sweep不值得；需不同几何目标及独立数据测试。 |
| Qwen topology整字闭合可做局部修复 | full1980结构保持4.4%、accepted0；raw-target mix Kai9劣于baseline。 | whole-glyph output改变字符形态/墨量，不局部修补；E2 summary与poster。 | 不重复作无门槛hard-target；若做局部候选仅保留人工确认的原像素identity。 |
| Ink area match能恢复正确笔形 | adaptive dilation screen10校墨，第二轮mix整体ink接近pair110但Kai9 IoU/SSIM仍低。 | area只校binary area/width，不校stroke endpoints/topology；[area match screen](../../../125/assets/hz_qwen_stroke_align_screen/summary.json) acceptance0。 | 只做候选筛选；要人工复核/第二seed/independent panel后才可做训练。 |
| decoder 10k能否改变视觉上限 | local decoder arm产VAE3k/6k/9k，metrics日志末step9150；cross-vae9k在两次Qwen training arms完成200图渲染eval。 | 本地截至12/6 capture无training completion证明10k结束；固定Generator只替换Decoder的cross eval不等于Generator objective提升。 | 已有9k可用于render subfrontier；需VAE9k固定latent同baseline再盲评，不可补称10k完成。 |
| mass-ortho可以无损加局部审美梯度 | 12/5首轮eval-import故障修复后，另有队列停止记录；12/6 capture见mass目录空，无训练/评测marker。 | 无run config/completion/eval权重或指标，代码仅是预案。 | NOT TESTED；只有先成功短测后再开新预算。 |
| topology loss修latent inversion拓扑 | P0.5第一版墨极性bug造成假的巨大Frag改善；短预算报告中worst20 A/B2.611/2.275可作历史探索记录，但random20 A1.567在后续ABC勘误中被明确作废，不作有效对照；后续ABC inversion更充分收敛A/B worst20 1.688/1.612、random20 1.199/1.344，B roundtrip .0209 vs A .0061。 | [`P05`](../../../1031/P05_TOPOLOGY_LOSS.md)保留较早预算，最终以[`ABC inversion`](../../../1031/ABC_INVERSION.md)及其机器JSON作后续证据；2.611是早期预算值，不等同被极性bug作废的random A1.567。 | 简单clDice不能重复当已知有效；latent inversion不是训练。 |
| 更长全局训自然修低支持Huizong | 100k→110k全局面板有改善，但Kai9/21的探索区间没有显示同步、一致改善。 | Kai9精确支持低/zero，草书未训；见per-image/bootstrap。 | 增加全局步数不是首选；先供独立真实支持和盲测。 |
| Frag降低代表修好 | 若干screen component count下降但也有missing/merge错误。 | Frag=`pred components/GT components`是净量；指标自身无法分裂漏笔/粘连原因。 | 不能单独复试/收门；需missing/merged与图像标注同时。 |

## Sources

- 最新12/6两round可核验的checkpoints/config/identity/complete/summary/批CSV_SHA/全21配对值：[remote read-only bundle](../evidence/latest_posttrain_20261206.json)。
- 12/5 arms checkpoint/eval identity and clusters:[provenance](../../../125/04_PROVENANCE.md), [bootstrap](../../../125/assets/metrics/paired_bootstrap_exploratory_20261205.json)。
- 12/6 raw Qwen generation and area-match screen:[raw topology summary](../../../125/assets/qwen21_topology_full/summary.json), [area-match screen](../../../125/assets/hz_qwen_stroke_align_screen/summary.json)。
- 12/2 support pilot:[raw result](../../../1201/support_sampling_pilot_results_20261202.json)。
- Foreground:[alpha2](../../../122/06_FOREGROUND_FM_RESULTS_20261203.md),[alpha.5](../../../122/08_FOREGROUND_ALPHA05_RESULTS_20261203.md)。
- Clean57k:[per-image summary+bootstrap](../../../125/assets/clean57k_eval/summary.json)。
- Metrics, invalid conversions, reused eval limitations:[evaluation](evaluation.md).


## 图片身份与缺口

[clean57k Kai9三列图](../../../method/figures/huizong/clean57k_huizong_kai9_pair110_1125_115k.png)是clean57k数据臂的GT/112.5k/115k源图拼版（以邻接JSON为准），不是Qwen area-matched训练输出。第一轮raw topology的本地[Poster及sample路径](../../../125/assets/hz_qwen_posttrain/poster.json)可核；第二轮area-matched目前只有完整评测终态及21项数值capture，尚无已本地校验PNG SHA的终点Poster。面积匹配的[十例筛查图](../../../125/assets/hz_qwen_stroke_align_screen/area_match_compare10.png)只显示候选target处理，不是训练后结果。
