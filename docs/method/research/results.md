# 实验结果、归因边界与分协议前沿

同一CSV/mask/eval参数是数值可比的必要条件，不是审美质量或数据/训练因果归因充分条件。开发面板已反复用于调参、没有第二训练seed和独立来源holdout时，描述为development tradeoff，不称accepted/best test model。E1=checkpoint/config/log marker；E2=机器CSV/JSON/manifest；E3=代码定义；E4=带来源报告/Poster；E5=README/计划；E6=推断。

## 可匹配范围内的局部Pareto

### 2026-11 Top8 binary S4与FLUX后训练（独立于full-clean）

16,228行Top8 binary训练表对应8位书家、15个实际Writer×Script槽（包含宋徽宗草书），不是后续124,486行、9槽的full-clean S4。历史报告记录binary scratch计划50k、实际停止32,564；本地ledger未找到terminal checkpoint SHA或completion，故仅把20k/30k两点作为已登记评测观察，不补推断32,564权重身份。固定test200的EMA/Heun50/CFG1评测中，base20k为SSIM .552783、LPIPS .383775、读光OCR Top1/Top5 52.49%/59.67%；base30k为.553895/.384704/51.93%/57.46%。该面板见过训练筛选，且两个点不足以确定收敛或过拟合起点。数据身份见[binary ledger行](../experiment_ledger.csv)，完整早期结果表和协议见[FLUX后训练报告](../../experiments/FLUX_WRITER20K_20261117.md)。

| branch / point | 8-writer SSIM | 8-writer LPIPS-VGG | 读光 Top1 / Top5 | 该作者的SSIM，相对base20k | 解释边界 |
|---|---:|---:|---:|---|---|
| 宋徽宗 FLUX +750 | .561975 | .377456 | 54.14% / 62.43% | 楷9例 .584534 vs .566387 | 单作者优化图全模型更新；没有同作者同预算GT-only臂。 |
| 宋徽宗 FLUX +1000 | .561762 | .378754 | 54.14% / 61.88% | 楷9例 .585319 vs .566387 | +750和+1000在指标上互有取舍。 |
| 怀素 FLUX +750 | .566265 | **.374394** | 51.38% / 59.67% | 草23例 .571165 vs .571290 | 最低LPIPS来自全200图汇总，不代表怀素自身SSIM改善。 |
| 怀素 FLUX +1000 | **.567044** | .375386 | 51.93% / 59.67% | 草23例 .571647 vs .571290 | 整体SSIM提高.014261，怀素切片仅+.000357；较大变化出现在其他书家。 |

同面板旧adapter分支从binary base30k EMA分出，测得的H1/H2节点都是各自计划的+3,000，而H2计划为+4,000：

| branch | overall SSIM / LPIPS | target-writer SSIM vs base30k | interpretation |
|---|---:|---|---|
| 宋徽宗 S1 +3000 | .554216 / .384318 | 楷 .570482 vs .567421 | 小幅切片改善；训练臂还涉及专属Writer残差。 |
| 宋徽宗 S2 +2500 | .554284 / .384306 | 楷 .571131 vs .567421 | 与S1接近；另增加宽度代理/patch FFL，非单变量证据。 |
| 怀素 H1 +3000 | .551732 / .386415 | 草 .554982 vs .572282 | 低于base30k切片。 |
| 怀素 H2 +3000 | .552431 / .385598 | 草 .560568 vs .572282 | 仍低于base30k切片；不是计划的+4000终点。 |

四臂训练范围、留出规则与新增Strong STD合同见[书家专项记录](../../experiments/WRITER_SPECIALIST_20261117.md)；同协议机器指标在[SSIM/LPIPS表](../../../assets/remote96_eval_20261121/reports/ALL_METRICS.md)。

早期30k后训练另属同日、不同评测批次：30k base为`.512013/.450220/.260638`，A0原GT续训40k为`.516402/.449293/.253412`，A使用14,875张IoU≥.70筛选增强latent并回填1,353张GT后为`.521327/.439233/.261172`，B原GT加感知约束35k为`.517925/.448847/.252441`（SSIM/LPIPS/Ink-IoU）。A相A0没有置信区间，筛选不是字符/书风人工验收；独立后处理器虽把IoU升至.271745，但LPIPS从A的.439233恶化至.499974。来源为[早期原始结果](../../../assets/klein_posttrain_20261117/export/REPORT.md)。

评测覆盖15个checkpoint×200图，按img_id固定噪声；SSIM为256灰度、Gaussian11/σ1.5相对二值GT，LPIPS-VGG v0.1为RGB256/[-1,1]。读光词表仅覆盖181/200；原GT Top1 68.51%、二值GT 67.40%，而怀素GT只有1/23可识别，因此低草书OCR不能直接解释为生成字错或草法退化。固定GT训练的DINO留字探针中，原GT自身Ridge为32.49%、二值GT34.99%，生成组范围18.50%–22.50%；T2手工探针的二值GT Ridge仅24.46%。这些探针不提供审美评分，模型间少量百分点差异没有独立seed支持。逐书家SSIM/LPIPS、OCR覆盖校准、DINO与T2定义分别见[数值表](../../experiments/FLUX_WRITER20K_20261117.md)、[本地评测归档](../../experiments/LOCAL_EVAL_20261121.md)和[OCR/风格评估](../../experiments/OCR_STYLE_EVAL_20261121.md)。

该binary test200并非全新字符测试：按binary训练CSV匹配，181/200字在训练全局出现，19字全局未见；102项「书家×字」有训练样本，其中86项精确「书家×书体×字」见过、16项只见同一书家另一书体，79项字符只见其他书家。测试与训练img_id交集为0，但这不能证明作品来源互斥。它与后续full-clean复用eval200不是同一合同。详见[binary数据证据核数](../evidence/data_models_followup.md)。

原S4主线的VAE灰度往返只显示平均宽度大体保持：宋徽宗楷20例原灰度输入2px骨架召回99.84%、逐图宽度中位数7.65→7.68px；怀素草32例原灰度召回98.31%，有细线支持31例的1px召回98.94%。带容差召回是特定样本几何统计，不证明所有细笔、枯笔或狂草连接都被保留。见[专用后训练合同](../../experiments/WRITER_SPECIALIST_20261117.md)及其[P0机器JSON](../../../assets/writer_specialist_20261117/P0_summary_v2.json)。

早期30k后训练批次与11月21日复评采用不同评测批次，不可拼成同一绝对排行榜。匹配预算A0原GT续训40k的SSIM/LPIPS/IoU为.516402/.449293/.253412，A使用14,875张IoU≥.70筛选增强图、其余1,353张回退GT，结果.521327/.439233/.261172；无置信区间，增强图筛选不是字符或书风人工验收。独立图像增强器后处理把IoU升到.271745，却把LPIPS从A的.439233恶化为.499974。来源为[早期原始结果](../../../assets/klein_posttrain_20261117/export/REPORT.md)。

### 自动代理与单一视觉裁判的校准范围

V1.1在同一200图上报告，怀素+1000长边线率从base20k的17.5%降至1.5%，边缘目标带外偏离从.1305降至.0047；该图像代理只测边框和灰边，不表示笔画结构修复。Writer-only CFG诊断只有base30k的32张固定噪声小面板：CFG1/1.5/2/3的OCR Top1分别16/31、14/31、13/31、14/31；CFG2降低同书体SWD却没有提高OCR，支持该样本范围内不把高CFG设为默认。V1.1全表、CFG分片和边界见[报告](../../../assets/remote96_eval_20261121/five_dimension_eval_1123_v11/REPORT.md)。

另一次Qwen3.8-27B Q4_K_M固定裁判赛从test200分层抽64图（每位书家8张；非草40、草24、UFSC 8），六组循环对局共384配对、A/B换位768次。综合意见换位一致81.0%，经换位去偏后208局有明确胜负、176局平局；结构、笔画与美学分项和综合高度重复，不能视作独立证据。flux_w3_0750相base20k Elo差+70.7，字级bootstrap 95%区间[+18.2,+127.6]；实际草书切片差+29.8，区间[−59.4,+127.2]；与GT_raw直接交手14胜、10负、6平，无法稳定排序。UFSC仅8图，区间宽。Patch分类器留字真迹Top1只有63.58%、未达75%准入门槛，未输出生成侧书家排名；配套40对人工盲评实际有效票0/40。自动裁判没有人工校准。V1.1重建的宋徽宗clean-reference池有明显筛选效应：旧边框门槛通过181/1,732张，放宽后1,731张；获救1,550张OCR Top1为50.5%，旧门内181张为21.9%，所以最终500张池内OCR 60.6%不能当作随机数据质量估计。协议、Elo、盲评和参考池审计见[冻结裁判原始报告](../../../assets/remote96_eval_20261121/five_dimension_eval_1123_final/REPORT.md)、[裁判区间CSV](../../../assets/remote96_eval_20261121/five_dimension_eval_1123_final/tournament/elo.csv)、[模型协议/盲评审计](../../../assets/remote96_eval_20261121/five_dimension_eval_1123_final/tournament/qwen38_protocol.json)及[V1.1清单报告](../../../assets/remote96_eval_20261121/five_dimension_eval_1123_v11/REPORT.md)。

| 子问题 | 候选与数值 | 维度间tradeoff | 可比边界/证据 |
|---|---|---|---|
| Top10 matrix64 S条件结构 | 同Top10 data/单seed/50k/val100：S0 SSIM.6027 LPIPS.3395 IoU.2859 Frag2.627; S4 .5988/.3405/.2951/2.299。Tol2 skeleton F1 S0.192/S4.196。 | S0全图/感知点值好；S4重墨区域IoU和tol-F1点值好。S4−S0多数paired CI跨0。 | 仅matrix64协议；100个评测字，分机器执行，无第二seed。E2 [`S_full`](../../../docs/1028/metrics/S_full.md),[`writer`](../../../docs/1028/metrics/writer.md)。 |
| Top10 J Decoder目标 | heldout187/短训5k: J0 .6149/.3220/.3437/Frag2.397; J2 .6198/.3150/.3447/2.236。 | Decoder可改善感知但Writer/Skeleton没稳定提高。 | 训练stage短、筛选panel；不可外推Top8，也不可把no-op D1b算decoder结果。E2 [J raw](../../../docs/1028/raw/J2/result.json)。 |
| Top8 full-clean pair110 | parent100k同一开发eval200@110k：`.530800 SSIM/.430544 LPIPS/.263299 InkIoU/.017452 SkelIoU/1.9113 Frag/.8896 ink ratio` | 字符cluster CI支持SSIM/LPIPS/IoU方向；Skel和Frag CI跨零。 | arm同时加pair sample和DeltaV；无test holdout/第二seed。pair110仅整体开发基线。E1+E2，[metrics/identity](../../../docs/125/04_PROVENANCE.md)。 |

### 1205 full-clean四臂：完整开发面板

固定`eval_test200.csv` N=200、EMA Heun50 CFG1、batch16、固定源行序噪声；`eval200`是复用开发集。五点均值依`SSIM/LPIPS/Ink-SSIM/Ink-IoU/strict Skel-IoU/Frag/soft-ink/near-blank`排序：

| 点 | SSIM | LPIPS | Ink-SSIM | Ink-IoU | Skel-IoU | Frag | soft ink | near-blank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| parent 100k | .525069 | .434477 | .398192 | .253640 | .017044 | 2.100234 | .900449 | .005 |
| env 103k | .522686 | .435518 | .397155 | .253495 | .017026 | 1.878507 | .918534 | .000 |
| env 110k | .524518 | .433580 | .398520 | .258239 | .017177 | 1.879063 | .916568 | .000 |
| pair 103k | .527751 | .432142 | .403960 | .260139 | .017598 | 2.133328 | .899367 | .000 |
| pair 110k | .530800 | .430544 | .407031 | .263299 | .017451 | 1.911323 | .889582 | .005 |

按192个字符簇做5,000次事后配对bootstrap，差值格式为`estimate [95% CI]`：

| 对比 | ΔSSIM | ΔLPIPS | ΔInk-IoU | ΔSkel-IoU | ΔFrag |
|---|---|---|---|---|---|
| env110 − parent100k | −.000556 [−.002713,+.001656] | −.000897 [−.002893,+.000930] | +.004598 [−.000634,+.010242] | +.000134 [−.000728,+.001015] | −.221171 [−.529279,+.079431] |
| pair110 − parent100k | +.005728 [+.002692,+.008938] | −.003933 [−.006493,−.001481] | +.009659 [+.002251,+.017406] | +.000408 [−.000479,+.001301] | −.188910 [−.456795,+.081258] |
| pair110 − env110 | +.006284 [+.003168,+.009620] | −.003036 [−.005699,−.000320] | +.005061 [−.002795,+.013060] | +.000274 [−.000574,+.001101] | +.032262 [−.207934,+.260772] |

仅pair110的SSIM/LPIPS/Ink-IoU方向区间不跨零；strict skeleton和Frag区间均跨零。env110主要有增加墨量/重叠的点估计，没有稳定SSIM增益。`std_envelope_pair`同时改变配对抽样与Δv损失，不能拆成单一损失因果结论。完整合同、checkpoint和metadata勘误见[01原始记录](../../../docs/125/01_STATUS_AND_RESULTS.md)；探索性评测bootstrap身份见[125 metrics](../../../docs/125/assets/metrics/paired_bootstrap_exploratory_20261205.json)。

## 2026-12研究臂（含完成、部分与未启动状态）

下列紧凑六值按 `SSIM / LPIPS / Ink-IoU / strict Skel-IoU / Frag / soft-ink ratio` 排列；Frag不是越低越好，soft-ink ratio以1为总墨量参考。

| Arm | 父点、数据、目标 | 结果 | 结论级别 |
|---|---|---|---|
| sqrt-support | full-clean@100k→103k，两臂各3k，同eval200/3090 CPU。 | sqrt−control InkIoU −.00076 [−.00550,+.00360], Skel −.00005 [−.00072,+.00059], component ratio +.107 [−.108,+.342]；六主指标CI全跨0。 | 未证明优势/等效；短程单seed。E2 [`pilot results`](../../../docs/1201/support_sampling_pilot_results_20261202.json)。 |
| foreground-alpha2 | same 100k parent, 3k matched, target-occupancy alpha2。 | 完整配对指标、预设门和身份见下方剂量分析。 | accepted=false；Ink-IoU增益伴随像素/墨量门失败。 |
| foreground-alpha.5 | same parent; weaker target-derived weight; reused eval200。 | 完整配对指标、95%字符簇CI与身份见下方剂量分析。 | inconclusive；超过像素guard，accepted=false。 |
| std_envelope | 100k→110k, W(STD), full-clean。 | SSIM .525069→.524518; IoU .253640→.258239; Frag2.100→1.879; ink.9004→.9166; paired SSIM/LPIPS/IoU差CI跨0。 | 墨量/分量趋势线索，没有稳健图像/拓扑净收益。E1/E2 [`ledger run report`](../../../docs/125/01_STATUS_AND_RESULTS.md)。 |
| std_envelope_pair (pair110) | 100k→110k; 25% crosswriter same-char/script pair sampling plus DeltaV gradient约25%。 | N200: SSIM .530800 LPIPS .430544 IoU .263299 Skel .017452 Frag1.911 Ink.8896；CI相parent前三项方向正。 | 联合干预；不是DeltaV消融；Kai9不共享整体收益。没有独立测试/第二seed。E1+E2。 |
| clean57k HZ-cur | pair110 parent; 57,074 Clean+ProvOnly rows, 12,393 re-encoded;全模型5k。 | Overall dInkIoU−.01824 [−.02763,−.00925], dFrag+2.1076 [+1.0763,+3.4693], dSoftInk−.08825 [−.11927,−.05925]；整体SSIM近持平。 | `accepted_model=false`。宋徽宗楷9/9及怀素草25项均未实现专项收益；其他7槽也退化。数据、采样、loss与全模型更新同时变化，不能归为单一原因。E1/E2 [完整合同与分组数据](#clean57k-合同与分组结果)。 |
| PatchGAN+LPIPS clean57k | 同pair110→115k但重加adversarial/perceptual+overink；不是上一行同臂。 | test200@115k SSIM.5303 LPIPS.4298 InkIoU.2445 Frag4.995 softink.7941；VAE9k render SSIM.5319但LPIPS.4317。 | 数据与目标仍混杂；结果偏碎/欠墨，不能说GAN本身导致。checkpoint SHA `6a90bbc…9d76a40`。E4日期快照；完整per-image 115k CSV当前未本地同步，不能形成clean57k单臂严格前沿。 |
| sharp4 FFT | pair110@110k→115k full-model highfreq weighted FM。 | Train/eval complete in dated queue;训练5000步67.6min约1.234step/s。最终handover matched panels有heldout数字，但无独立accept。 | COMPLETED arm，candidate优劣与协议见下Sharp4条目；队列原始记录 [`Sharp4 report`](#sharp4完成部分停止与未启动)。 |
| sharp4 Pixel local | 原full-clean pair110 low-t pixel arm。 | 首次cache KeyError@111740；修复后继续并于11:46 CST stop@113890；112.5k有有效snapshot。 | ABORTED/partial；无115k训练终点，heldout只作snapshot结果。N=154 supported-panel 的SSIM/LPIPS点估计略好，IoU/strict-Skel略差；其余LPIPS/50k臂未启动。 |
| Decoder polish 100k fixed-generator | U-Net@100k固定；decoder tail训练identity声称10k，Qwen rounds later cross-useVAE9k | 12/6远端read-only：identity记录10,000-step计划、B8×accum4；metrics JSONL last step9,150；发布VAE 3k/6k/9k目录；21:57只读capture没有10k completion/contract marker，非12/7实时状态。交叉VAE N200 eval完成，与base generator输出分开身份。 | Decoder arm PARTIAL at last log snapshot; 9k artifact真实存在，但交叉render eval不补齐训练终态/accepted 10k。E1/E2 latest remote source bundle。 |
| Mass-Ortho mid | `spec/config`方案为S4@100k low/mid-t proxy gradient | 12/5初queue的import故障后来已修复并重拉；12/6证据记Decoder日志末9150、VAE9k已发布，而Mass目录为空无config/completion/eval。队列的人工停止原因见日期报告；本地完整终态capture未包含该queue_status字段，故不以空目录证明全部历史都未尝试 | 按现存证据列NOT_STARTED/NOT VERIFIED；没有训练或评测结果可报告。E1/E2目录capture，停止原因仅E4日期报告。 |
| Huizong whole-image Qwen target screening | full-clean全部1980 Kai GT，Qwen2.1 Turbo,8step,seed90。 | ink retention .24575; structure preserved4.394%; repair-like .606%; accepted0。 | raw整图重绘不是无损局部修复。E2 [`summary`](../../../docs/125/assets/qwen21_topology_full/summary.json)+[poster](../../../docs/125/assets/qwen21_topology_full/poster_top30.png)。 |
| **Raw topology mix50** (round1) | 25%原GT+25%raw topology Qwen+50%其他槽；pair110@110k→115k；pair=0, local pixel。CKPT SHA `1d4daf7f…23710d`。 | Global .534972/.430029/.251826/.016836/Frag1.912/ink.8462；Kai9 .643422/.302784/.250719/.028241/2.537/.71969；VAE9k Kai9 Frag2.237但IoU/ink不变。 | Kai9对pair110墨量/IoU退化；原始目标不取代pair110。E1+E2 [two-round remote-eval snapshot](../evidence/latest_posttrain_20261206.json)。 |
| **Area-matched mix50** (round2) | 新建独立data/latent；逐Qwen图作0–12px binary area dilation to target ink area；25%原GT+25%校准目标+50%8槽replay；same pair110@110k→115k，5k，pair=0, local pixel，lr1e−5。completion step115000/requested115000, stopped=false, 3206s；CKPT SHA `20a35348…b2237`, size1851282428, `.pt.done` size/SHA一致。 | Overall N=200 .531524/.430855/.259400/.017044/Frag1.652/.89126；VAE9k .532460/.434934/.259495/.016406/1.46976/.89258。Kai9 N=9 .633300/.301734/.275932/.030121/1.52403/.91118；VAE9k .633422/.306538/.276317/.029499/1.24554/.91129。 | Area-target vs raw-target Kai9均值dSSIM−.01012,dLPIPS−.00105,dIoU+.02521,dSkel+.00188,dFrag−1.01293,dInk+.19149。两个single-seed臂的训练目标不同，未提供新paired CI或独立测试。**Vs pair110@110k同idx N=9** area arm dSSIM−.01911,dLPIPS+.01672,dIoU−.02563,dSkel−.00226,dFrag−.83637,dInk+.09963：像素/Ink IoU未优于baseline，Frag虽低不能区分连笔还是误连。面积校准相raw target缓解了欠墨，尚未证正确拓扑或审美改善。VAE9k是单独render override，不是新UNet。 E1+E2; complete, checkpoint marker, identity, evaluation and all 21 paired rows/CSV hashes in [read-only capture](../evidence/latest_posttrain_20261206.json)。 |
| CV micro-bridge | 10 selected current Kai GT, heuristic Hermite bridge allowed only darkening. | 10/10 component count down; Frag1→.742, mean changed pixels.954%, InkIoU .949; merged components mean1.4. | screen候选，T junction潜在错接，需要人审，不自动进入train。E2 [`summary`](../../../docs/125/assets/cv_bridge_10/summary.json)。 |

### Clean57k 合同与分组结果

`S4_top8_flux_full_posttrain_1205_clean57k_hz_cur` 从 pair110@110k（SHA256 `f3a27082…ea00588`）全模型续训5,000步；数据为57,074行v2 Clean+ProvOnly，其中12,393行重编码、44,681行复用旧latent。目标抽样为宋徽宗/楷12.5%、怀素/草12.5%、其余7槽75%；损失为W(G)+25% Δv、两目标槽低/中噪pixel监督与mass-neutral PCGrad。终点115k `stopped=false`，用时8,511.96秒，checkpoint SHA256 `479a3608…f83ddac`；112.5k SHA256 `aa1958c6…91023fb0`。评测合同固定为`eval_test200.csv` SHA256 `e9f53859…e90d5b2e`、EMA、Heun50、CFG1、batch16、按源行序固定噪声、N=200。wrapper中的`identity.device=3090_gpu`是硬编码错误，实际训练/评测在4090。面板为复用开发集，无独立测试或第二seed。完整分组bootstrap在[`05报告及机器JSON`](../../../docs/125/05_CLEAN57K_RESULTS_20261206.md)；本节的子组数字供主结果查阅。

| 子组 | N | pair110→112.5k：SSIM / LPIPS / Ink-IoU / Skel-IoU / Frag / soft ink | pair110→115k：SSIM / LPIPS / Ink-IoU / Skel-IoU / Frag / soft ink |
|---|---:|---|---|
| Overall | 200 | .530800/.430544/.263299/.017452/1.9113/.88958 → .529356/.429645/.249177/.017296/2.6763/.83562 | .530800/.430544/.263299/.017452/1.9113/.88958 → .530515/.429450/.245061/.017450/4.0189/.80133 |
| 宋徽宗/楷 | 9 | .652411/.285013/.301566/.032379/2.3604/.81155 → .631689/.306039/.206030/.031229/3.1934/.64138 | .652411/.285013/.301566/.032379/2.3604/.81155 → .621700/.321154/.183140/.025577/4.8442/.59877 |
| 宋徽宗/草（未训练槽） | 12 | .470300/.498882/.133607/.012765/3.2283/.47536 → .468767/.499474/.106740/.010351/5.9074/.35496 | .470300/.498882/.133607/.012765/3.2283/.47536 → .468325/.501037/.095300/.009723/9.2731/.30389 |
| 怀素/草 | 25 | .576724/.419769/.166098/.011913/2.5510/1.00847 → .573344/.415044/.167936/.013085/3.8310/.97426 | .576724/.419769/.166098/.011913/2.5510/1.00847 → .576940/.416197/.162629/.014160/5.4369/.89128 |
| 其他7槽 | 179 | .528741/.433280/.270069/.017015/1.8005/.92127 → .528272/.431178/.260895/.017061/2.4337/.87761 | .528741/.433280/.270069/.017015/1.8005/.92127 → .530099/.430096/.258214/.017560/3.6252/.84486 |

指标顺序同表头；`Frag`越低越好，soft ink以1为参考。115k相对pair110的5,000次按汉字簇配对bootstrap（overall N=200/192簇；楷9、徽宗草12、怀素草25；其他槽179/171簇）显示：overall Ink-IoU −.018238 [−.027634,−.009245]、Frag +2.107596 [+1.076309,+3.469298]、soft ink −.088252 [−.119274,−.059247]；宋徽宗楷SSIM −.030711 [−.054434,−.003029]、LPIPS +.036141 [+.010133,+.060809]、Ink-IoU −.118426 [−.175305,−.065639]、Skel-IoU −.006802 [−.013937,−.001213]、soft ink −.212777 [−.278022,−.154547]；宋徽宗草、怀素草与其他槽的完整逐指标差值和区间见原始[bootstrap JSON](../../../docs/125/assets/clean57k_eval/paired_bootstrap_115k_vs_pair110.json)。结论是本臂不接受，112.5k也未恢复到pair110；宋徽宗草是未训练槽外推，不能解读成该槽专训失败。主要证据：[分组均值](../../../docs/125/assets/clean57k_eval/summary.json)、[112.5k身份与指标](../../../docs/125/assets/clean57k_eval/complete_112500.json)、[115k身份与指标](../../../docs/125/assets/clean57k_eval/complete_115000.json)。

### Sharp4：完成、部分停止与未启动

合同回到原版124,486行、9槽full-clean，不含宋徽宗草书与clean57k。四臂预设为：pair110→115k全模型FFT高频加权FM；pair110→115k局部pixel sharp/complete；相同起点局部LPIPS-Alex/EdgeGram/Radon；以及full-clean@50k→60k全模型FFT。共同batch512/micro128、EMA .999、warmup200、固定噪声EMA Heun50/CFG1评测；各短臂评112.5k/115k，50k臂评55k/60k。Step0发现旧PCGrad空间权重/归一化问题并从新队列移除；新pixel/感知路径做过2步真实冒烟。

| 臂 | 实际状态与证据边界 |
|---|---|
| `freq_sharp_pair110` | pair110@110k全模型续训5k，以W(G)+25% targeted Δv和latent 2D FFT高频FM；峰值LR2e−5。115k完成，耗时67.6分钟、1.234 step/s，112.5k/115k checkpoint与eval200落盘。handover独立评测的115k SHA `e0b352e9404c2bd16bcf3965325977655706779198ddcead4877bd67b7241261`；heldout-supported N=154/308生成：SSIM .52131、LPIPS .43755、Ink-IoU .30408、strict Skel .02416、Frag 1.4656、soft ink .86662。相同协议pair110对应.52331/.43660/.30743/.02435/1.3796/.85295，FFT点值没有整体领先；无第二seed，accepted=false。完整generated counts及heldout身份见[`final_ckpt_eval/metrics_summary.csv`](../../../docs/handover/assets/final_ckpt_eval/metrics_summary.csv)。 |
| `pixel_sharp_complete` | 计划低噪`t∈[.02,.30]`的Sobel/Laplacian、core-fill、crispness与单侧over-ink监督，只解冻R2+I1和`decoder.2/output`；111,740先因`ReferenceBank`缓存`KeyError: 205277`退出，修复后续训至113,890并停止。112,500是有效原子快照，SHA256 `16bd8763beee8ecc81c70e173b0666a927727b61e4f9e8b254bcca2fcf48e06f`；113,890不是发布checkpoint，未到115k或完整终点评测。相同handover heldout N=154/308生成：SSIM .52467、LPIPS .43477、Ink-IoU .30644、strict Skel .02395、Frag 1.2787、soft ink .85309；pair110为.52331/.43660/.30743/.02435/1.3796/.85295。pixel snapshot的SSIM/LPIPS点值略好、IoU/Skel略差；评估终点不等同训练完成，也不能单凭Frag下降称修复。指标逐项见[同一CSV](../../../docs/handover/assets/final_ckpt_eval/metrics_summary.csv)。 |
| `lpips_aesthetic_struct` | 未启动；没有训练或评测结论。 |
| `from50k_freq_sharp` | 未启动；没有训练或评测结论。 |

因此不能把KeyError步数写成终点，也不能把修复续跑后的partial结果写成完整臂。原始dated queue合同与Poster逐字 provenance 仍由[`06报告`](../../../docs/125/06_SHARP_4ARM_QUEUE_20261206.md)及其JSON保存；pixel停止现场见[训练日志](../../../training.md)与[checkpoint登记](../../../docs/handover/records/root/ckpts.md)。Sharp4不得与后续独立patchGAN、Qwen mix50 pixel runs混为一臂。

### Qwen-Image-2.1 Turbo：筛查协议、运行身份与边界

断笔筛查使用4090远端`/root/Workspace/xy/qwen-calli-20261023/model`（`QwenImage21Pipeline`，README标识Qwen-Image-2.1 Turbo），当前训练GT作输入，不把模型输出递归作输入。抽样为10个宋徽宗楷断笔候选；8步、`true_cfg_scale=1.0`、seed90、512×512、CPU offload。四个原始提示词及sample sigma逐字保存在[10例summary JSON](../../../docs/125/assets/qwen21_repair/summary.json)；标签分别是`wire_weld`（细线焊接）、`topology_close`（拓扑闭合）、`turbo_steps`（分四步定位/补接/锁宽/核对）和`english_action`（英文细线补接）。四种单提示词均未获接受；其中拓扑闭合平均ink retention仅.3477、missing 6.6，整图取墨并集平均改动88.7–93.5%像素，非局部无损修复。完整逐字文本即上述JSON中的`protocol.prompts`；数据版本、文件身份与复现实验说明见[07报告](../../../docs/125/07_QWEN21_REPAIR_SCREEN_20261206.md)。

全量拓扑闭合筛查继续复用seed90/8步/512协议；300例先预编码text/vision和VAE条件latent，再用diffusion batch2及VAE slicing，实测text约.26s/张、diffusion+decode约1.73s/张，300例端到端约12分钟；初始CPU-offload单图流程为26.77s/张。优化后1,980例端到端约70分钟估算。300例结构保持7.0%、repair-like 2.3%；full-clean宋徽宗楷全量1,980例结构保持4.4%、repair-like 0.6%、ink retention .24575，均不通过，也不进入训练原图替换。[300例](../../../docs/125/assets/qwen21_topology_300/summary.json)与[1,980例](../../../docs/125/assets/qwen21_topology_full/summary.json)JSON为逐协议/逐指标来源；另有[笔宽/面积匹配10例筛查](../../../docs/125/assets/hz_qwen_stroke_align_screen/summary.json)，area-match只调总墨面积，不等于拓扑/字形修复。

后续两条pixel mix50均从pair110@110k本地微调5,000步至115k：固定为宋徽宗楷25%原GT锚点+25%合成目标，其他8槽回放50%，local unfreeze、`t∈[.02,.30]`、LR1e−5、pair loss关闭；其中一条用raw topology目标，另一条用逐图binary ink area匹配的Qwen输出。两条数据集均126,466行，训练终点均`stopped=false`；checkpoint SHA分别`1d4daf7f…23710d`和`20a35348…b2237`，identity/resolved-config SHA分别`1aa61bd1…381e43`/`45d72084…d288f0`与`611047ae…4e5a53`/`078f6a1b…52d5b9`。在固定`eval_test200.csv` SHA `e9f53859…e90d5b2e`、N=200、EMA Heun50 CFG1下，raw topology全局为`.534972/.430029/.251826/.016836/1.9118/.84621`、Kai9为`.643422/.302784/.250719/.028241/2.5370/.71969`；area-matched全局为`.531524/.430855/.259400/.017044/1.6522/.89126`、Kai9为`.633300/.301734/.275932/.030121/1.5240/.91118`。指标顺序SSIM/LPIPS/Ink-IoU/strict Skel/Frag/soft ink。area-match比raw缓解Kai9欠墨，但两臂都没有独立偏好或第二seed，且area-matched Kai9多指标仍低于pair110；不得当作已验证字形修复。第三种VAE9k结果是decoder override而非新U-Net身份。其他分组、CSV/summary SHA及completion细节见[完整只读capture](../evidence/latest_posttrain_20261206.json)及[04证据入口](../../../docs/125/04_PROVENANCE.md)。

### Foreground alpha剂量与固定16梯度诊断

alpha2 matched arm用同一100k父点在3090续训3k，差异是`normalize_mean(1+2×target ink occupancy)`，batch512/micro256、seed90、optimizer/RNG/EMA和restart合同匹配。固定开发eval200 n=200上，alpha2相control的Ink-IoU +.04665 [+.03700,+.05638]、strict skeleton-IoU +.00124 [+.00032,+.00215]；SSIM −.03979 [−.04601,−.03378]、LPIPS恶化+.01709 [+.01275,+.02141]、soft-ink从.8982升至1.3207。预注册scalar screen判regressed，`accepted_model=false`；tol2/tol4 skeleton F1分别+.00860和+.01752、Chamfer−1.224px，不能抵消像素/墨量guard失败，component-ratio safeguard也失败。

alpha=.5另做同父点matched 3k dose run。相control SSIM −.01269 [−.01525,−.01024]、LPIPS恶化+.00523 [+.00320,+.00728]、Ink-IoU +.02092 [+.01605,+.02616]、soft-ink由.8982升至1.0432；tol2 Skeleton-F1+.00359 CI跨0，tol4+.00740。95%字符簇bootstrap的0支持(n=80)、1–4支持(n=61)、5+支持(n=59)三组均见Ink-IoU上升，同时SSIM下降并增墨。结论`inconclusive / accepted_model=false`，不重复做强度sweep。两者都使用target-derived foreground weight，重加权经验目标；eval200为复用开发面板，无第二seed或独立holdout。

“乘”`img204638`为黑底白字。官方Ink-IoU control .0591、alpha2 .0697；仅翻转该行的冻结sidecar敏感性结果分别为.3536、.3878，不改变官方比较。它不是全局极性规则，详见[极性与literal-source审计](../../../docs/122/07_POLARITY_AND_CLEANING_AUDIT_20261203.md)。

fixed16为3090 FP32/TF32-off训练样本诊断，不保存权重，16项与eval200/fixed28交集为0；基线约20.16秒/6.72GiB，正交变体45.21秒/8.05GiB。投影前latent美学/mass梯度bin mean cosine为−.1621/−.1008/+.0373，最大绝对值.426/.470/.837；投影后mean约0、最大绝对值≤1.19e−7。映射过U-Net Jacobian后，美学/FM参数梯度范数比为.0322/.0518/.1464；与FM参数梯度的cosine由−.0005→.0409、.0347→.0462、.3830→.4280，故latent空间正交没有使parameter gradient解耦。固定步长2.1008e−4虚拟更新的指标方向混合；这是局部敏感性诊断，不证明训练收益、泛化或缺笔修复。身份及原始结果见[`fixed16 spec`](../../../assets/posttrain_1203/decoder_gradient_fixed16/spec.json)、[baseline](../../../assets/posttrain_1203/decoder_gradient_fixed16/result.json)、[orthogonal variant](../../../assets/posttrain_1203/decoder_gradient_fixed16/result_ortho.json)。
## 21格Huizong/support结果

固定21-item table由Kai9/Cursive12组成。Kai9支持数以[`sharp_partial_huizong_kai9.json`](../../../docs/125/assets/sharp4_partial/sharp_partial_huizong_kai9.json)为准；旧报告“8/9≤2”漏计了一项，实际是8/9≤1、9/9≤2。Kai9支持为1/1/0/0/1/1/1/0/2，8/9≤1、9/9≤2；all 12 cursive属于full-clean未训练slot。pair110−100k全21 dSSIM +.000081, dLPIPS +.002472 (worse), dInkIoU −.006266, dSkel −.001247；六CI全跨零。Kai9 pair110−100k dSSIM +.000744,dLPIPS+.000619,dInkIoU+.000296,dSkel−.001209；CI跨零。不可因全局eval200的pair110有正向点估计/CI就说Huizong有获益。原表 [huizong per-image](../../../docs/125/assets/metrics/huizong_per_image_20261205.csv),[summary](../../../docs/125/assets/metrics/huizong_summary_20261205.json),[bootstrap](../../../docs/125/assets/metrics/paired_bootstrap_exploratory_20261205.json)。

P0 proxy gate使用非随机train9及同一21个eval records，proxy标签复用SSIM/Ink-IoU；所报草书rank AUC反映该代理标签的排序一致性，而不是新增人工偏好。它不是human quality评估、不独立于原指标；`gate_pass=true`只授权后续短screen，非审美改善结论。`docs/125/assets/metrics/p0_offline_gate_20261205.json`。

## Pareto比较规则

严谨frontier首先分协议：Top10 matrix64、Top10 J、Top8 full-clean eval200、synthetic-target arms、decoder cross-render各自独立。每个候选行按pixel/perceptual(SSIM/LPIPS)、content/readability(OCR/人工字形)、geometry(IoU/tol-Skel/断笔/粘连/width)、writer/stylistic identity(source-heldout)、generalization(char/source holdout)、cost(params/memory/speed)分列。任何轴未评就标UNKNOWN，不能移入frontier。现有数值没有独立source holdout、非GT偏好评价、seed方差，因此没有可核验的current model winner跨维Pareto声明。pair110当前只是开发baseline。

## 失败实验卡片

| 假设 | 操作/观察 | 根因与可追复证据 | 是否值得复试 |
|---|---|---|---|
| GT前景加权会修断笔 | alpha2/.5提升mask overlap但SSIM/LPIPS恶化、墨量上升。 | `W(X)`重加GT ink像素贡献，改变条件risk；[`foreground report`](../../../docs/122/06_FOREGROUND_FM_RESULTS_20261203.md)。 | 原样强度sweep不值得；需不同几何目标及独立数据测试。 |
| Qwen topology整字闭合可做局部修复 | full1980结构保持4.4%、accepted0；raw-target mix Kai9劣于baseline。 | whole-glyph output改变字符形态/墨量，不局部修补；E2 summary与poster。 | 不重复作无门槛hard-target；若做局部候选仅保留人工确认的原像素identity。 |
| Ink area match能恢复正确笔形 | adaptive dilation screen10校墨，第二轮mix整体ink接近pair110但Kai9 IoU/SSIM仍低。 | area只校binary area/width，不校stroke endpoints/topology；[area match screen](../../../docs/125/assets/hz_qwen_stroke_align_screen/summary.json) acceptance0。 | 只做候选筛选；要人工复核/第二seed/independent panel后才可做训练。 |
| decoder 10k能否改变视觉上限 | local decoder arm产VAE3k/6k/9k，metrics日志末step9150；cross-vae9k在两次Qwen training arms完成200图渲染eval。 | 本地截至12/6 capture无training completion证明10k结束；固定Generator只替换Decoder的cross eval不等于Generator objective提升。 | 已有9k可用于render subfrontier；需VAE9k固定latent同baseline再盲评，不可补称10k完成。 |
| mass-ortho可以无损加局部审美梯度 | 12/5首轮eval-import故障修复后，另有队列停止记录；12/6 capture见mass目录空，无训练/评测marker。 | 无run config/completion/eval权重或指标，代码仅是预案。 | NOT TESTED；只有先成功短测后再开新预算。 |
| topology loss修latent inversion拓扑 | P0.5第一版墨极性bug造成假的巨大Frag改善；短预算报告中worst20 A/B2.611/2.275可作历史探索记录，但random20 A1.567在后续ABC勘误中被明确作废，不作有效对照；后续ABC inversion更充分收敛A/B worst20 1.688/1.612、random20 1.199/1.344，B roundtrip .0209 vs A .0061。 | [`P05`](../../../docs/1031/P05_TOPOLOGY_LOSS.md)保留较早预算，最终以[`ABC inversion`](../../../docs/1031/ABC_INVERSION.md)及其机器JSON作后续证据；2.611是早期预算值，不等同被极性bug作废的random A1.567。 | 简单clDice不能重复当已知有效；latent inversion不是训练。 |
| 更长全局训自然修低支持Huizong | 100k→110k全局面板有改善，但Kai9/21的探索区间没有显示同步、一致改善。 | Kai9精确支持低/zero，草书未训；见per-image/bootstrap。 | 增加全局步数不是首选；先供独立真实支持和盲测。 |
| Frag降低代表修好 | 若干screen component count下降但也有missing/merge错误。 | Frag=`pred components/GT components`是净量；指标自身无法分裂漏笔/粘连原因。 | 不能单独复试/收门；需missing/merged与图像标注同时。 |

## Sources

- 最新12/6两round可核验的checkpoints/config/identity/complete/summary/批CSV_SHA/全21配对值：[remote read-only bundle](../evidence/latest_posttrain_20261206.json)。
- 12/5 arms checkpoint/eval identity and clusters:[provenance](../../../docs/125/04_PROVENANCE.md), [bootstrap](../../../docs/125/assets/metrics/paired_bootstrap_exploratory_20261205.json)。
- 12/6 raw Qwen generation and area-match screen:[raw topology summary](../../../docs/125/assets/qwen21_topology_full/summary.json), [area-match screen](../../../docs/125/assets/hz_qwen_stroke_align_screen/summary.json)。
- 12/2 support pilot:[raw result](../../../docs/1201/support_sampling_pilot_results_20261202.json)。
- Foreground:[alpha2](../../../docs/122/06_FOREGROUND_FM_RESULTS_20261203.md),[alpha.5](../../../docs/122/08_FOREGROUND_ALPHA05_RESULTS_20261203.md)。
- Clean57k:[per-image summary+bootstrap](../../../docs/125/assets/clean57k_eval/summary.json)。
- Metrics, invalid conversions, reused eval limitations:[evaluation](evaluation.md).


## 图片身份与缺口

[clean57k Kai9三列图](../figures/huizong/clean57k_huizong_kai9_pair110_1125_115k.png)是clean57k数据臂的GT/112.5k/115k源图拼版（以邻接JSON为准），不是Qwen area-matched训练输出。第一轮raw topology的本地[Poster及sample路径](../../../docs/125/assets/hz_qwen_posttrain/poster.json)可核；第二轮area-matched目前只有完整评测终态及21项数值capture，尚无已本地校验PNG SHA的终点Poster。面积匹配的[十例筛查图](../../../docs/125/assets/hz_qwen_stroke_align_screen/area_match_compare10.png)只显示候选target处理，不是训练后结果。
