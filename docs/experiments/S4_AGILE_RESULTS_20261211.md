# S4 agile 实施阶段记录，2026-12-11

> 2026-12-12 中午复核。以下是按时间追加的过程记录。[最终进展与下一步](../../1212.md) 和 [复算记录](s4_3090_20261212/replay.md) 更正了后文的指标解释。C2 全量 T 的 53.21% 是同图分类，固定书家跨图为 61.13%。12 张面板实际为楷 5、行 6、草 1。Wave2 和 pair110 的 Fsoft 诊断均已完成，仍缺一步解码验证。

## 现场与隔离

- 目标主机为 `3090`，GPU 为 RTX 3090 24 GiB，`/root/Workspace` 起始可用 4.1 TiB。现有 `dit_s4_serve` PID 664632 / port 7860 保持运行，本任务仅使用 `/root/Workspace/DiT/runs/kg_s4_agile/`。
- 父点 `S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt` 可在服务仓库读取，step=110000，包含 `delta/ema/opt/scheduler`；本轮没有修改父 checkpoint 或服务树。
- 原始训练表 `assets/flux-full/train.csv` 为 124,486 行，SHA256 `89819ae7ae51bbd80d57e5403a8986d5fab4d3f04393a620d08e6657e0a1ccbe`。STD key 覆盖 7,812 个 `(script_id, character)`，缺失 0。源 STD 是黑底白字，隔离目录中的 `std_white128/` 显式反色为白底黑字，原始 STD 未改。
- 作品分组后 320 个 source group，其中 11,214 行没有作品标识，只能按来源级分组；按组稳定切分 90/10，未宣称拥有细粒度作品隔离。

## Sprint 1 真实执行

- 新的 metadata-v2 几何 builder 生成两份 `[124486,5,128,128]` int8 mmap、属性数组、Parquet 属性表、只读身份 manifest 和完成/有效位图。2026-12-11 15:16 UTC+8 记录 `124486/124486` completed、valid、0 rejected。高墨量/极性歧义按 `ambiguous_polarity_or_solid` 拒绝；本数据集实测当前 0 行命中此门。原清洗集历史高墨候选统计 56 行与本次几何拒绝不是同一统计，不能互换。
- Fsoft 从 20,000 个有效行开始流式训练，然后在缓存完成后切换全缓存训练 5 epochs。真实 run `fsoft/latest.pt` 记录最终 `step=15055, epoch=5, loss=0.0534055`，约 579,505 次样本曝光；配置 batch=64、BF16、base_channels=32、seed=90。峰值阶段监控为 96–99% GPU 利用率、约 342–346 W、总显存约 9.9 GiB（含既有 serving 5.56 GiB）；持续功率目标满足。
- 这些训练结果属于旧方向场定义：旧实现对水平/竖直场合理，但交叉审计发现 ±45° 细笔 `median hypot(U,V)=0`。这是出乎意料的关键科学问题，不能将该 Fsoft checkpoint 用于 C2/F1。
- 已修正 U/V 为结构张量切线双角方向场，并加入 0–165° 每 15° 合成线段角度和模长 smoke；`python -m tools.geometry_memmap.smoke` 通过。修正改变了监督标签，旧 cache/Fsoft checkpoint 只作为旧定义结果保留。新训练需使用新 cache 路径、新 manifest hash 和从头初始化的 Fsoft 权重，不得 resume 旧权重。

## Sprint 2 C2 预检

- 原始九槽数据里怀素草书只有一位作者。C2 要求每个参与 CE 的书体至少两个作者；真实 reader 因此将书体 8 的 2,442 行排除于 C2 分类训练，保留其在源 cache 和原 manifest 中，并把理由写入 `slot_filter.json`。训练集/验证集在其余楷/行书体上分别 113,480 / 8,564 行，实际有效 writer-slot/script-slot mask 为 2×7。
- 3090 真实 16 样本 CUDA BF16 G/T/B 前反向检查通过，49/49 参数梯度有限。C2 全量训练尚未启动；怀素专属原型、独立 2AFC、笔法特征字符探针仍未实现，`accepted_for_generator=false`。

## 当前阻塞和恢复点

- 恢复执行前先确认新 U/V smoke 与 source rows 极性字段，再在独立目录 `runs/kg_s4_agile/cache/geometry_structure_v2/` 用同一 124,486 行 CSV 生成新缓存，完成状态为 124,486 后检查 0/±45° 与 90°真实样本面板，再从头启动 Fsoft。
- S4-G3 尚只有 route-bank 模块，仍未接入 `style_matrix` runner 的 parent checkpoint、冻结 C2/Fsoft、辅助 loss、高 t 回读和固定面板链路；不可启动 G3 30K。
- Field-FM 只有 F0/F1 代码 smoke；其方向损失也依赖修正后的 U/V，故新 cache 完成前不可启动正式 10K。

## 代码与检查点

- 主干提交包括 `f463990f`、`af0894e5`、`1fd63a47`、`affbb8af`、`3e379459`、`53a8cd7f`、`273fcb9c`、`0d5e0416`、`1884082f`、`87de50d9`、`246e0b83`、`cad35329`、`b855ee2d` 和结构张量方向修正提交。
- 3090 当前旧 cache 位于 `/root/Workspace/DiT/runs/kg_s4_agile/cache/geometry/`；旧 Fsoft checkpoint 位于 `/root/Workspace/DiT/runs/kg_s4_agile/fsoft/latest.pt`。两者属于旧方向监督定义。
- 新 cache/Fsoft run 尚未完成。所有训练状态以 3090 `status.json`、`train.log`、checkpoint 和 `monitor/latest.json` 为准。

## 新方向场版本进度（2026-12-11 15:39 UTC+8）

- 旧 Fsoft 已正常完成 5/5 全缓存 epoch，最终 step 15,055、loss 0.0534055。新结构张量方向定义改变目标标签，因此旧 checkpoint 保留作旧方案训练记录，未用于新版本恢复。
- `geometry_structure_v2` 在隔离目录从 124,486 行同一输入重建。约 15:39:21 status 为 29,440/124,486 rows completed/valid，workers=24，manifest 与 bitmap 已先行发布。
- 新 Fsoft `fsoft_structure_v2` 从头启动，配置 batch64/worker4/seed90/5 epochs；15:39:18 step100 loss 0.1519，约 669 samples/s，GPU 97%、344W、9.9GiB。该高损失是新标签初始状态，不能与旧版末轮 loss 直接比较；待缓存完成后看固定验证/视觉结果。
- 修正 smoke 已覆盖 12 个方向（0–165°，15°间隔），要求骨架中位方向模长>0.5且双角角误差<15°；结构张量版本通过。完整缓存构建与真实方向面板尚未完成。

### 更新，2026-12-11 15:42 UTC+8

- direction-v2 cache `geometry_structure_v2` 已到 76,672/124,486 行 completed/valid，0 rejected；manifest 与 cache metadata 记录的输入 CSV SHA 均为 `7435f2af9f9c726856f8bf4be811085cf04e1870df2be04485b4faf74f8a0cbb`。期间一次临时改写 rows.csv 补极性标记会更改 SHA，已用同一确定性 `prepare_rows.py` 恢复原始内容，重核 hash 与 metadata 完全一致；原清洗图为 canonical 白底黑墨，cache manifest 明确 `invert_polarity=false`。
- 新 Fsoft 从头训练至 step 1,150，stream phase loss 最近 `.1017`，早期波动 `.067–.152`；随着 ETL供数出现等待，GPU 峰功率从 344W 降至约 205W。缓存完成后会改为全量 5 epoch 阶段再追求功率饱和。
- Fsoft integration synthetic smoke、geometry 的断点续建及 12 方向结构张量 smoke 均再次通过。

### 更新，2026-12-11 15:48 UTC+8

- `geometry_structure_v2` 已完成 124,486/124,486 行、有效 124,486、拒绝 0，独立目录与 source CSV hash 固定。
- 新 Fsoft 已完成第 0 轮并进入全缓存 epoch 1，step 4,150、loss 0.060916，累计样本吞吐约465.7 samples/s。3090 监测 GPU 利用率 98%、功率约343W、总显存约9.9GiB。
- 该 loss 只能与同一 v2 标签定义后续 checkpoint 比较；Fsoft 训练完成后仍需生成真实方向面板检查细笔、45°方向模长及错误极性候选，再进入 C2 训练。

### 更新，2026-12-11 15:54 UTC+8

- 结构张量方向 v2 缓存完成 124,486/124,486 行，`valid=124486, rejected=0`，cache 路径与旧定义完全分开。
- v2 Fsoft 已进入全缓存 epoch 3，step 8,450、最近 loss 0.05455、samples/s 585.9；GPU 约97%、344.9W、总显存9.9GiB。checkpoint `fsoft_structure_v2/latest.pt` 持续原子更新。
- 目前完成的是几何角度合成扫描与模型训练过程证据；9槽真实方向面板尚未完成人工复核。C2正在用 v2 metadata 等待 Fsoft 结束后启动，C2准入仍 false。

### 更新，2026-12-12 00:00 UTC+8

- direction-v2 全量几何 cache 完成：124,486/124,486 行 completed/valid、0 rejected。缓存独立路径 `runs/kg_s4_agile/cache/geometry_structure_v2/`，完整 manifest/cache identity 与 source CSV SHA 一致。
- v2 Fsoft 完成 5/5 full-cache epochs：step 10,906，末轮 loss `0.0531901`，batch64、base32、BF16、seed90；运行高负载区间 GPU 利用率 97–99%、功率 343–345W、总显存约9.9GiB（含 S4 serving 约5.56GiB）。
- 真实 val 诊断面板已保存为 `fsoft_structure_v2/val_panel12.png`，配套 `val_panel12.json` 记录12个 row_id/writer/script/character、方向中位模长和切线角。尚未人工逐格核查缺笔/伪影，故 Fsoft 状态为 validated candidate，不准入 C2生成器支路。
- 下一步用 v2 metadata 启动 C2 实际训练。数据过滤排除怀素单作者草书2,442行；三分支已通过真实16样本 CUDA前反向。C2 `accepted_for_generator=false`，等待25 epoch/早停验证、独立2AFC复核、笔法字符探针和怀素原型项。

## C2 与 Field-FM 阶段更新，2026-12-12

- v2 C2 真实训练已完成：6 epochs / 10,638 steps，best validation total loss `1.1206277`。最后一轮验证总 loss `1.1249381`；G/T/B 槽准确率 `.4598/.4101/.3384`，批内同字同书体 2AFC `.5982/.7054/.4821`，每分支配对数112。验证数据按 source-group 固定切分；训练只覆盖楷/行两种多作者书体，排除怀素单作者草书2,442行。`accepted_for_generator=false`，待独立2AFC、字符分类探针、怀素原型损失及真实面板复核。
- Field-FM 队列在 C2 结束后自动启动，F0 已实测 step1 loss `1.16808`、step50 `.14936`、step100 `.11343`；当时3090采样为 GPU100%、346.96W、22.93GiB/24GiB。此时F0仍在运行，无 checkpoint终点；F1仅排队，未见实测。
- 随后3090 SSH连续超时，当前 F0/F1 进程、最终 checkpoint、完成状态无法复核。监控与日志保留在远端隔离 run root；不把这次启动快照写成10K完成或Go结论。

## Sprint 2/4 update，2026-12-12

- C2 结构场 v2 run 完成 6 轮 / 10,638 steps，best val 总 loss `1.1206277`，last val `1.1249381`。末次 G/T/B 槽准确率 `.4598/.4101/.3384`，batch内同字异家2AFC `.5982/.7054/.4821`（每分支112对）。笔势 T 的批内点值最高，但它不是独立评测，所有分支均低于提案预期72%，且缺独立2AFC、字符探针和怀素prototype；生成器准入仍 false。
- 单作者怀素草书 2,442 行被 C2 槽内分类过滤，原cache/manifest保持完整；active split 113,480 train / 8,564 val，2个书体×7个writer槽。过滤映射与excluded rows存于远端 `critic_structure_v2/slot_filter.json`。
- Field-FM F0 从 v2 cache 启动，step750 loss `.079239`（base only）。3090功率347W、显存22.93/24GiB、利用率100%；F0按1,000 steps保存，尚无首个checkpoint；F1待F0按串行队列完成后运行。
- Field-FM F0 checkpoint gate已通过：step 1,000后在 `field_fm_structure_v2/f0/latest.pt` 保存原子 checkpoint，当前 step1,100、loss `.0673`。显存22.93GiB/24GiB、GPU100%、功率347.9W。F0继续到10K，F1仍串行等待。
- F0 已推进到 step6,150，最近 loss `.06038`，step6,000 checkpoint 已原子替换；GPU100%、347.8W、22.93GiB。F1 仍等待 F0 10K 结束，未并发抢占显存。

### F0/F1 loss探针，2026-12-12

- F0 step100为`.1134`，step1000附近降至`.0673`，step10000末步`.06791`，全程 `consistency=0`。完整 F0 训练时间因跑在3090+现有serving且F0大模型占显存约17.4GiB、总占用22.93GiB，阶段实时 throughput取不同区间约需用保存日志复算；在线样本持续显示GPU100%、约347–349W。
- F1初始step1总loss1.1302，其中base1.1209与consistency0.1861（系数0.05后贡献约0.0093）；step50总.3323/base.3257/raw consistency.1314；step150总.1299/base.1275/raw consistency.0487。正则分项在早期有实际梯度贡献，需观察训练是否稳定及最终指标/面板。
- 当前F0/F1共用 v2数据协议但训练噪声/seed固定90；正式Go/No-Go仍需完成两臂10K、保存checkpoint，并生成同样本/噪声/采样步数的 F0/F1/Fsoft/父VAE对照面板。训练loss不能替代笔锋视觉比较。

### F0/F1 10K阶段更新，2026-12-12

- F0 F1结构场匹配配置各以10,000 step为预算。F0已完成10,000 step，末步总/base loss `.067910`，无F1 consistency项；10个checkpoint间隔已写，末checkpoint按 step=10000 核实。
- F1由串行队列在F0结束后启动。step550总loss `.07884`、base `.07770`、原始consistency `.02272`，乘权重`.05`后consistency贡献约`.00114`。显存总23.09/24GiB、功率349.3W、利用率100%；F1 step1000 checkpoint尚未发布。
- Go/No-Go尚未得出。需等待F1 10K完成，并按相同验证行、相同初始噪声、同一采样步数生成F0/F1对照；当前只比较训练损失不符合视觉裁决合同。

## Wave 1 B分支实物验尸，2026-12-12

- 从 v2 验证 split 取同字同书体“去”的行书两位作者，row_id=11842/writer5 与 row_id=115936/writer1。用当前实现直接调用 `extract_brush_patches(image, geom, 48)`，检查了 `grid_sample` 实际输出图像patch，不只看中心坐标。
- 两行各8块patch的暗墨像素占比范围分别 `.290–.812` 与 `.168–.618`；没有全空背景patch，中心在归一化 `(x=col,y=row)` 坐标中，肉眼可见都采到真实笔画或转折。panel=`runs/kg_s4_agile_review/B_patch_audit.png`，identity/每块墨率=`B_patch_audit.json`。
- 四个“方向”patch的中心在第一作者约 `(-.02,.03)–(-.03,.10)`，第二作者约 `(.01,.08)–(.05,.21)`，高度集中且画面明显重叠；后四个高曲率块覆盖左右转折/长笔。故坐标反转/采空假设不成立，旧B低分更可能是方向桶中心过于集中、无序池化/局部上下文不足及仅训练6轮的组合。仅两例尸检不能证明B的根因，也不能断言128²没有笔法信息。
- 原审计记录的 B branch step-run validation 2AFC 为 `.4821`、slot accuracy `.3384`，支持“当前B实现未通过”；后续 `M_full`（全图单主干）和单方向T runner用新的验证协议再检验。未修旧B，保留作为负结果。
- 后续只读量化 `B_patch_audit.json`：两个样本各方向patch 6个矩形两两IoU均值`.578`、最大`.853`，12对中8对IoU>.5；方向patch墨率均值分别`.764/.610`。曲率patch的6对IoU均为0，墨率均值`.384/.303`。这定量支持“方向桶集中重叠、不是采空”，但n=2不足以外推全验证集。

## Wave1 T全量配对复评，2026-12-12

- **撤回此前 74.53%/楷79.11%/行61.41%及作者矩阵。** 它们是同一张图上的目标 writer logit 与 rival logit 比较，不是两个样本间2AFC；旧计算脚本还对每作者/字只取代表行。不能用作2AFC或Wave2胜负证据，代码审计更正见 [S4_T_PAIR_MATRIX_20261212.md](S4_T_PAIR_MATRIX_20261212.md)。
- 真正跨图2AFC对 C2 `best.pt` step1773 在全部8,564有效验证行上计算，1,354个 script/character group、46,444个有向判决。结果来自远端 `critic_structure_v2/pair_eval_full.json`：G `.69740`，T `.53206`，B `.52037`；楷T `.51988`/41,854决定，行T `.64314`/4,590决定。图像重复用于多组作者对，决策不独立，且书体判决量不平衡；这是开发诊断，不是准入结论。
- 这项更正**改变Wave2解释**：当前已训练C2的T子分支没有展示有效跨图作者区分力。Wave2计划中的新M_T单主干仍未训练，因此T评测不能证明M_T必然失败，但也不能再作为现成赢家。M_img/M_T/M_full须用同一主干、source-group切分、正确跨样本pair公式重新比赛；达到稳定≥75%且赢过M_img以前，不放行Wave3或S4-G3。

## Wave1 均衡 F0/F1/pair110 面板复核，2026-12-12

- 使用v2 validation固定12个身份（9槽各1例，另加宋徽宗/黄庭坚/米芾额外例），噪声seed 9012–9023，50步Heun。F0/F1均由10K checkpoint采样；pair110来自EMA step110K；图、row/seed/checkpoint/STD-writer-script条件sidecar在 `runs/kg_s4_agile_review/balanced/`。
- 视觉显示极性核对通过。此缩略面板中F0/F1的全局墨形很接近，但相对GT有增粗、局部锯齿/粘连；F1 skeleton覆盖主笔画结构，没有显出稳定超过F0或pair110的细笔优势。n=12且Field无writer/STD条件、pair110带条件，故这只是分布探测面板，不能做严格因果比较或Go决定。
- 未完成的生成域探测：pair110真实生成图送入Fsoft v2，并检查输入梯度有限非零。它需要兼容serving checkpoint/decoder和isolated训练venv，暂未产出；记录为blocked，不伪称完成。

## Wave2 F0/F1/pair110 固定面板，2026-12-12

- 均衡支持槽面板12个v2验证身份已完成：楷5例、行6例、草书怀素1例；F0/F1/pair110均使用同 row_id、seed9012–9023、Heun50，pair110 checkpoint=EMA@110000。pair110输出12/12非空且row/seed identity完全一致；截图与manifest在 `runs/kg_s4_agile_review/balanced/F0_F1_pair110_panel.png` 和 `F0_F1_pair110_manifest.json`，逐样本墨率另存 `ink_summary.csv`。
- 显示极性已离线复核：GT与pair110原为白底黑墨，F0/F1的I输出需显示为`1-I_pred`。原第一版面板曾把GT/pair110额外反色，已由正确极性的CPU重拼版本替代；交付版四列墨率均在 `.064–.391` 有墨范围。
- 12例均值墨率 GT/F0/F1/pair110=`.1941/.1967/.2712/.1955`，F1比F0平均多墨 `.0745`。肉眼查看缩略面板时，F0/F1多数格相近，局部F1有增墨或多出枝形（如“乘”“中”），未见稳定细笔断裂改善。pair110条件包含作者+书体+STD，F0/F1无条件，因此只算有限视觉参照，不能做严格条件相同的生成因果对照。
- F0/F1 10K训练和panel已经结束，但这12张小面板不足以满足作者逐样本审阅及F1是否锐过pair110的完整Go/No-Go；Field-FM当前没有晋级30K的充分证据。

## Wave2 补充：样本平衡 F0/F1/pair110 与评测更正，2026-12-12

- 修正版生成面板从 Fsoft-gen-check 提供的全怀素草书12样本面板改用 balanced support 行：作者涵盖颜/王/欧/宋/苏/黄/怀/米，书体包括楷/行/草，seed9012–9023。Pair110 使用隔离 server venv 的严格 EMA checkpoint `0110000.pt`，`generate()` 单字 API 返回12/12有效图；serving PID和服务资产未修改。F0/F1字段来自各自step10000 checkpoint，与pair110按同一row identity和seed合并。
- 第一版面板把已是白底黑墨的 GT 和 pair110 做了 `1-gray` 反相，人工发现并纠正；最终 [F0_F1_pair110_panel.png](../../runs/kg_s4_agile_review/balanced/F0_F1_pair110_panel.png) 与 manifest sidecar 使用统一白底黑墨显示。脚本在 CPU 本地重拼，无额外GPU；CSV `ink_summary.csv` 用原图、F0/F1 I通道及pair110图像测了同一阈值墨率，12/12 identity与seed匹配，所有列非空。
- 12样本平均 ink fraction GT/F0/F1/pair110分别 `.1941/.1967/.2712/.1955`，F1相对F0 +`.0745`；肉眼缩略图未见稳定细笔/出锋优势，部分样本F1明显增墨。因模型条件和解码体系不同，这只是条件不匹配的有界参考，不作因果或作者风格胜负声明。Field-FM 10K探测完成，30K扩展判为不放行。
- Pair110 API 初试 `_start_ar` SSE只返回“开始生成0/1”无样图；通过 isolated serving `src` package shim和 serving venv直接调现有 `generate()` 成功，训练代码无需改动。pair110图片/manifest本地留于 `runs/kg_s4_agile_review/balanced/pair110/`。
- 更正Wave1旧 T 数字：在 `S4_T_PAIR_MATRIX_20261212.md` 中确认此前74.53%用了“同一图目标writer vs rival logit”而非跨图2AFC，已撤回。修正后是T53.21% overall（46,444有向判断），Kai51.99%、Xing64.31%；详见更正文档，不用于准入。
