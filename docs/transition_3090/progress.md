# 执行进度与当前证据

最后更新：2026-12-11（Asia/Shanghai）。此文件是唯一全局进度台账；远端事实均注明采样时点。遵守用户最新边界，本轮不检查或触碰4090任何进程、服务或GPU。

## 当前验收状态

| 工作线 | 状态 | 证据与未完成项 |
|---|---|---|
| 4090生产服务 | 本轮未核验 | 用户当前限定磁盘文件操作；未检查进程、服务、GPU或公网入口。最后可引用的健康证据是历史09:31/11:12采样，不表示当前状态。 |
| 3090独立服务 | 基础部署与低负载实测通过 | 三模型/stock VAE/STD、九槽、异常输入、缺字跳过及认证公网生成通过。pair110串行N=3为0.140–0.220s，并发2请求均成功0.206/0.291s；已有单波4请求seed7301–7304全部成功，耗时0.888–1.027s。匿名`/openapi.json`公开schema；客户端断开不取消已接受生成。冷启动p95、长稳、高并发压力及服务端取消/timeout控制NOT VERIFIED；实际重启恢复演练未做。SSH key和服务未动。 |
| 双机同seed | N=1/节点 | pair110/苏轼/行/“天”/seed20261210/Euler4/CFG1；MAE0.206/255、SSIM0.99785。不可外推全槽或总体性能。 |
| 40万数据备份 | PASS | raw manifest412,169行，clean393,486行，341,606张SHA唯一图片；3090逐图异常0，source alias覆盖及metadata校验通过。非全上游未裁剪原图备份。 |
| Workspace DiT清理 | 唯一DiT目录已收敛到训练数据/部署模型/代码文档 | 2026-12-10 20:20 (+08)实测：Workspace总量3,779,302,944,768B，used2,572,820,781,056B，available1,014,469,971,968B(72%)。唯一`/root/Workspace/DiT`为16,476,000,256B；assets 7,775,244,288B，flux-full 7,656,583,168B，runs 5,553,946,624B（仅三份指定服务checkpoint/marker/identity），data 7,965,532,160B。顶层只存在一个DiT*目录，ChipDiff-main、DiT_clean_v5、DiT_archive_closeout和旧备份均已删除/清走。训练集124,486+124,486、WikiArt子集5000张均位于唯一DiT/data；STD、stock VAE及三checkpoint均保留。
| 文档瘦身 | formal入口/索引终验通过；transition目录收敛 | catalog675项、图片索引5,539项/586,960,912B；README62行；457篇Markdown中1,828条相对链接及134条相对图片引用均解析、缺失0。docs历史快照仍见final snapshot；本轮新增`docs/method/research/closeout_assets_20261210.md`，记录最终资产合同与重要事故摘要。transition计划和进度为当前执行总账。 |

## 磁盘采样历史与最新值（2026-12-10）

较早的08:47–13:32样本均为历史采样。最新已核 Workspace/DiT最终状态见工作线表；晚间执行窗口df available增长包含共享文件系统并行变化，不按单批释放累计。

| 时间 | Workspace容量 | 已用 | 可用 | `/xy`逻辑 / allocated | `/xy/DiT`逻辑 / allocated | 说明 |
|---|---:|---:|---:|---:|---:|---|
| 08:47–08:50 | 3,779,302,944,768B | 3,012,212,719,616B | 575,035,654,144B | 438,057,703,483 / 447,784,820,736B | 315,783,980,306 / 324,136,280,064B | 每个根路径分别调用du -sxb与du -sx -B1，避免硬链接扣减。 |
| 09:27–09:31 | 3,779,302,944,768B | 3,011,716,136,960B | 575,532,236,800B | 437,531,147,323 / 447,244,759,040B | 315,783,980,306 / 324,136,280,064B | QEMU build后验；删除前后根du差额匹配候选，df共享窗口单列观察。 |

本次采样由独立SSH命令按每个根路径分别执行逻辑与allocated du。QEMU build删除前后，`/xy`逻辑du下降526,556,160B、allocated du下降540,061,696B，与目标大小对应；这项目标级allocated释放由独立根目录差值证明。即时df仅增532,283,392B，差7,778,304B受共享盘同期写入影响。删除shell exit=1原因未知，不据此声称删除命令正常完成，但目标状态和差值结果已复核。旧07:xx/08:16把多参数du硬链接剩余量误作总目录大小、把allocated混作逻辑值，均作废。

11:11–11:12 (+08)最终只读采样：`/root/Workspace`容量3,779,302,944,768B，used 3,018,147,303,424B、available 569,101,070,336B（85%）。`/root/Workspace/xy` allocated 447,244,763,136B、logical 437,531,148,922B，较09:31仅+4,096 allocated / +1,599 logical B。Workspace available较09:31减少6,431,166,464B，但`/xy`几乎没变化，因此不能将该共享文件系统差额归给本轮删除；增长来自其它空间或同期写入。采样同窗4090 S4 PID2395249、有效tunnel PID2368908和7860 listener不变，本地GET HTTP200/0.022s；无生成或写操作。

## 清理manifest汇总

当前manifest 302条/13列，ID与path唯一；D1c权重误删、DiT_old恢复后授权删除、runs_5050越界整树删除后恢复并迁移等事故分开登记。旧DiT/xy批次以及本轮已完成项目清理逐项见manifest；本轮新增ChipDiff、clean_v5目录合并、旧备份删除和flux-full历史输出瘦身记录。不能将父目录差额与子项合计重复记作净释放。runs_5050与D1c@1000评测证据已直接归档3090，并按用户“3090有副本则4090可删”要求删除4090旧checkout副本。runs_5050曾被越界整树删除，后从3090恢复到原路径并核对，再归档后删除；事故不计批准节省。

此前eval1123提取的llama.cpp b12648运行时树清除1,150,642,038逻辑B；官方固定版本包可重取但发行tar已删。该删除窗available增加1,150,779,392B。其余确认删除：MOSS重复PNG/pyc、v54重复点、三份VAE末步重复payload、eval1123重复CUDA tar/judge输入包、D Inductor/Triton缓存、glyph stripped辅助点、公开DiT-XL/2-256权重、instskel20逐值相同latent、HCSU tie/bei乱码展开副本和重复metadata tar。canonical数据/权重、服务资产、评测/诊断记录保留。D1c@1000权重误删且无法恢复原SHA的勘误继续保留。

QEMU 8.2.7生成式`build/`缓存删除后验证：目标缺失，源码/configure与安装前缀保留，安装版SHA一致；本地/公网真实生成均通过。目录logical 526,556,160B、allocated 540,061,696B；前后`/xy`根du降幅与此匹配。df窗口差受并发写入影响。删除shell退出1的原因和stderr不可得，但目标状态、根目录差值、服务健康分别核实。

## 已知大项和未完成边界

- 旧`archive_experiments`和其生成图/权重已按完成项目策略清理；本条历史内容只用于说明清理边界，不表示目录仍在4090。
- 08:16目录快照仅作历史起点；完成项目收尾后只保留训练输入、服务模型、STD/VAE和代码文档。
- `_backups/dataset_20260923.tar.gz`与三组parts payload已按用户默认删除；小`PARTS.sha256` sidecar保留。3090 UNIFIED_RAW不证明覆盖旧包，故来源副本丢失风险已记入manifest。`_rescued/20260913_backup/eval_imgs`约6.26GB图像payload已删，60.7MB records保留。
- `gt_mask_w7_train.npy`1.704GB已按默认删除策略删除；builder与源输入保留，但没有声称逐点重建等价。`data/shards_img_aug.disk_bak`为ramdisk链接目标丢失后的唯一恢复目录，仍保留。 |
- 3090的冷启动p95、长稳、高并发压力、服务端resource cap/取消及真实冷启动恢复仍未验。当前OpenAPI schema匿名可见。4090只做轻量生成门，不压测。
- 2026-12-11按用户最新要求整理本地Git并推送代码/正式文档；不重置工作树，不提交权重、tmp构建产物或过期下载脚本。4090服务与3090 SSH密钥不在本轮修改范围。

Goal保持active：DiT已按用户完成项目规则完成大头瘦身，只保留训练数据、三份服务模型、STD、stock VAE、代码和文档。WEAVE等无关目录未碰。3090服务冷启动恢复、容量压力/p95、长稳和多seed双机一致性未验证；4090线上状态本轮未检查。

本次新增cleanup事故：清理owner删除`/root/Workspace/xy/DiT_old`前未查到manifest显式RETAIN；十个v34-e2e不同SHA checkpoint (steps500-5000, 3,110,894,330 logical B)随整树一起丢失。当前`infer_joint_skel.py`默认引用`assets/results/v34_e2e/joint_005000.pt`，证明静态使用路径；已界定搜索未找到副本，`DiT_backup_1016_052855.tar.gz`尚未完整校验权重内容，恢复状态保留UNRESOLVED。incident独立登记，不纳为获批清理收益。不得清除原manifest项、推断可恢复或改写另一项D1c@1000错误删除勘误。

assets最后分目录du为117.66GB allocated（批次交错，非最终父树合计）。Generic48潜变量25 shard已删；eval样本首批85,737 PNG约2.13GB logical，但allocated/pre-FD未知；后续D/F+D/D1/F组已再删26,100 PNG，约285MB logical/336.9MB allocated，D1c_s1000整目录和300张图片未动。其他assets仍按默认删除继续批量清理，metrics/config/source metadata保留。

非DiT `3dtex`约29.78GB留待负责人决定后续用途；`qwen-calli`公共模型权重32.44GB及HCSU重复展开树已删除，元数据/脚本/研究报告保留。原始备份tar与parts payload按用户默认策略删除，未证明可由3090 clean derivative等价恢复，作为已丢失历史源包风险记录。DiT_old十个RETAIN v34 checkpoint被误删且恢复待查；该事件不是合规清理收益。

`_rescued/20260913_backup`08:43有限采样为6,324,903,654B逻辑 / 6,772,862,976B allocated：约236,175张逐checkpoint eval PNG及1,810个记录文件。v8a最大子树约1.63GB，56个step样图均有独立run/step身份；中央ledger将三实例分别记PARTIAL，当前规范输出树已缺失，未证可重建/重复。故整项暂留UNKNOWN，按逐个来源映射收敛，不能凭图多直接批删。

2026-12-10 10:22–10:24对DataLoader/转换进程作只读核验：未发现checkpoint/DataLoader转换run，本机工作区无`exps/`路径。仍运行的PID2111551为HuggingFace/Xet下载CLPD至`/root/Workspace/ShanShui/data_raw/small_sources/CLPD`，fd持有该目录`.lock`及`.incomplete`文件；父PID2111550计划做MD5映射，另有PID2111370等待VLM分类。未停止任何任务；复核时GPU utilization为95%，因此本轮不做清理或新GPU任务。该会话实为ShanShui数据工作，不是DiT checkpoint转换。

2026-12-10 10:17再次只读复查同一进程族：PID2111551下载器和父PID2111550仍在，PID2111370仍处于等待VLM的shell；下载器fd继续指向CLPD `.lock` 与 `.incomplete` 文件。工作区仍无 `exps/` 目录，没有证据显示这是checkpoint转换/DataLoader训练任务。进程与ShanShui数据任务保持不动。

2026-12-10剩余范围续审：4090通过已验证SSH alias `4090`（`ssh -o BatchMode=yes -o ConnectTimeout=8 4090`）恢复连接。外部共享/3090密钥与授权文件未读写或变更。三组源parts（clean_full 63、HCSU 123、MCCD 127）仅做metadata stat与清单顺序/尺寸核对，未重哈希；历史J盘ALL DONE收据无法在当前4090/3090找到接收端、镜像manifest或逐片收据，UNIFIED_RAW是不同清洗合同，三组继续保留。HCSU精确逻辑payload为12,841,399,271B，已纠正此前多计23,604B的manifest/资产表。早前SSH超时未能复现，原因未知。

按中央registry限定审计：`data/skel`allocated 8,521,924,608B、logical 7,860,760,076B；base/fame、e/tj/eval扩展、final PNG及legacy latent均对应不同训练/输入合同，没有整目录删除证据。`data/top10_style23`allocated 5,637,541,888B，W3/W7及augmentation均有引用。1,704,067,200B的`gt_mask_w7_train.npy`可能是可重建mmap cache，builder输入仍在，但未核对重建内容/顺序，维持保留待验候选；无活动DiT trainer/evaluator的进程快照不能代替重建等价证明。`archive_experiments/results_legacy_s1_to_s32/results`的五个XL rank/head checkpoint分别有中央37k评测，`v8_3stage`两终点有独立100图复测，`v3a_xl`终点有中央记录；均无安全删除依据。`qwen_lora`树有远端文档/脚本绝对路径引用，不整体删除。抽样审计不替代剩余目录分类。

4090 `final_random_eval_20261206`中23份已完成run的`validation.csv`均301,003B、SHA一致，并与规范root `train_sampler_400.csv`逐行等同。完成标记、请求manifest、汇总脚本及中央台账使用规范root输入，未见下游依赖这些派生CSV。已按清单删除精确23个普通文件；逻辑减少6,622,066B，allocated减少6,971,392B且删除窗口df变化匹配，规范CSV stat未变，4090服务进程、隧道与监听保持不变。随后11:11–11:12 Workspace available较09:31少6,431,166,464B而`/xy`只变+4,096 allocated；差值属于其它共享空间/同期写入，不能外推为本轮净释放。

全仓链接终验按CommonMark解析457篇Markdown：1,828条相对文档链接及134条相对图片引用目标缺失0；修复Windows绝对图片路径、失效内部标题链接，并将S4历史报告incoming refs迁到方法/数据合同入口。catalog 675行、image inventory 5,539项/586,960,912B。索引和deployment历史样本已复核。Git本轮保持未提交、reset或clean。
13:11–13:12 +08最终复采：Workspace容量3,779,302,944,768B、used2,935,133,999,104B、available652,114,374,656B（83%）；`/root/Workspace/xy/DiT` allocated275,202,129,920B；`/root/Workspace/xy` logical338,792,983,002B / allocated347,540,500,480B。S4 PID2395249、Cloudflare PID2368908、S5 cpolar PID1343892及7860 listener存活，本地GET HTTP200。

13:24:37–13:25:11后续样本在父树遍历过程中测得Workspace容量3,779,302,944,768B、可用654,926,675,968B；`/xy` logical335,498,535,989B / allocated344,014,888,960B，`/xy/DiT` logical267,633,669,752B / allocated271,676,518,400B，`exp-std`allocated2,414,559,232B。采样与同一时间段删除并发，不将父树delta归因单一事务。S4/tunnel/legacy S5 cpolar PID正常，7860 GET200。
13:32:49 +08后验：Workspace容量3,779,302,944,768B、used2,936,683,921,408B、available650,564,452,352B（82%）；`/root/Workspace/xy/DiT` allocated271,676,518,400B。S4 PID2395249、S5 cpolar PID1343892、Cloudflare PID2368908、7860 listener运行，本地GET HTTP200/0.0237s。


## 2026-12-10 晚间磁盘清理续记

- 仅做文件操作；未检查或触碰4090进程、服务、GPU、公网入口，3090服务与SSH密钥未改。
- 旧 `/root/Workspace/xy/DiT` 曾从约271.68GB allocated降至2.80GB，之后全树通过4090→3090直接tar复制到 `/root/Workspace/DiT_archive_closeout_20261210/legacy_xy_checkout_20261210`。4090源清单与3090目标路径+大小清单均为19,931项且完全相同；随后删除4090旧checkout：19,931 regular files、2,744,570,411 logical B、2,790,961,152 allocated B、22个未跟随符号链接。新 `/root/Workspace/DiT`未操作。
- `DiT_old`树另直接归档到3090，20项源/目标清单匹配后删除3,114,733,568B allocated；恢复包 `DiT_backup_1016_052855.tar.gz` 直传3090后两端SHA256一致 `818c065e2868503f289e842888f68fb5118cac3b6c47204b380d725281046b8c`，4090副本删除。v34最初误删事故保持单独登记。
- `UNIFIED_RAW`在3090已验收；删除4090源树393,494文件、6,535,634,084 logical /7,344,263,168 allocated。该源树清洗合同不代表所有上游未处理图像均有备份。
- `HCSU`直接迁至3090，源/目标逐路径大小清单匹配67,836文件、13,174,163,764 logical B；删除4090源树，分配13,324,926,976 B。此副本与UNIFIED_RAW合同不同。
- 用户明确授权删除3dtex；4090源树删除16,603文件、29,792,410,937 logical /29,833,420,800 allocated。先前临时传至3090的两份副本随后按用户指令一并删除；不保留3dtex备份。
- `exp-std`曾发生整树误删，越过runs_5050 RETAIN；随后从3090恢复至原路径，6659文件路径/大小匹配归档且与旧checkout顶层副本递归相同；之后整树归档并随4090旧checkout删除。D1c中心评测证据312项、8,912,896 B分配，亦归档3090。两项事故均保留在cleanup_manifest，不将误删过程作为合规删除节省。
- 晚间最新4090采样：`/root/Workspace`容量3779302944768B、used2667458031616B、available919790342144B；`/root/Workspace/xy` allocated18898427904B。`xy`仍剩DiT_backup 767725568B、qemu-8.2.7 868773888B、os-toolchain729370624B、selection parts322883584B、moss-calli371187712B、selection stage388526080B等。


### 补充：HCSU与3dtex源清理

- HCSU从4090直传3090 `/root/Workspace/xy_archive_20261210/HCSU`，逐路径+大小清单匹配67,836文件、13,174,163,764 logical B；4090删源分配13,324,926,976B。它与UNIFIED_RAW清洗副本合同不同。
- 3dtex按用户明确授权直接删除。4090源树删除16,603文件、29,792,410,937 logical /29,833,420,800 allocated；3090收到两份临时拷贝后按用户要求均删除，不保留备份。
- 以上操作均未检查或触碰4090进程、服务、GPU；3090服务和SSH密钥未动。


## 2026-12-10 Workspace DiT 收尾

- 删除`/root/Workspace/ChipDiff-main`（420文件，2,272,136,084逻辑/2,272,964,608分配字节）。
- 将`DiT_clean_v5_20261128`唯一训练输入并入`/root/Workspace/DiT/data/clean_v5_20261128`：124,486张原始图、124,486张clean train256目标、CSV、metadata、protocol和manifest。两份图像清单各124,486项，relative path/size完全相同。`assets/flux-full/train256`现链接至新目录，follow-link检查124,486张。旧clean_v5目录删除，257,918文件、11,066,642,353 logical /11,496,087,552 allocated字节。
- 将5000张WikiArt v35训练图目录移至`DiT/data/wikiart_v35_train512`；移除16个旧分片包，数据目录大小538,255,360B。文件名编码形式与源tar目录名曾有格式差异；抽取完成后保留统一提取树，不保留parts。
- 修复stock VAE实体路径：从遗留bundle挪至`DiT/pretrained_models/sd-vae-ft-ema`；遗留S5目录与资产包删除。
- 依completed-project规则精简`assets/flux-full`：保留根train CSV、train256链接、clean_v2_57k、共享latents、area-match/topology训练集；runs只保留full100/Qwen-area115k/pair110三份checkpoint及身份文件。删除其他八个历史run家族、final_random_eval、legacy96_eval、posttrain_1205可选VAE9k和其它旧flux结果；assets下仅保留flux-full及serving STD。保留checkpoint SHA再次核对与models.md相同。
- 收尾文档在`/root/Workspace/DiT/docs/method/research/closeout_assets_20261210.md`，仅摘要三服务模型合同、训练数据、V46结果及D1c、DiT_old、runs_5050事故。清理明细在本地`docs/maintenance/cleanup_manifest.csv`。
- 本次没有检查或触碰任何4090进程、服务或GPU，也未改3090服务或SSH密钥。Workspace采样72%使用率，DiT目录16.48GB。Goal保持active：后续需完善当前磁盘清理manifest行数/本次删除实际量、校验Workspace DiT根目录单一性并复核文档/台账一致性；禁止据此声称服务当前健康。


### 2026-12-10 20时后 DiT 项目收敛

- `/root/Workspace` 顶层现在只有一个DiT目录 `/root/Workspace/DiT`；`ChipDiff-main`、`DiT_clean_v5_20261128`、`DiT_archive_closeout_20261210`、旧训练part备份和 `/root/Workspace/xy/DiT_backup` 已删除或已移除。其他Workspace项目（尤其WEAVE/ShanShui）未触碰。
- train256输出124,486张及原始训练图124,486张已迁入 `DiT/data/clean_v5_20261128`；两组路径/大小manifest各自匹配，`assets/flux-full/train256`链接指向新位置并跟随校验124,486张。WikiArt v35提取训练集5,000张已迁入 `DiT/data/wikiart_v35_train512`。
- 单页总结 `DiT/docs/method/research/closeout_assets_20261210.md` 保留V46点值、D1c误删、v34恢复与runs_5050范围事故；不保留closeout图片或历史checkpoint。
- stock VAE实体位于 `DiT/pretrained_models/sd-vae-ft-ema`。仅保留full100、Qwen-area115k、pair110三份S4 checkpoint；三份SHA256已核对为文档身份值。`flux-full`保留train CSV、train256、clean_v2_57k、latent、Qwen area/topology训练数据。
- 已清理flux-full其余历史run/检查点、legacy96/final_random评测输出、VAE9k及其他旧资产；采样保留量flux-full 7,656,583,168B allocated，其中runs 5,553,946,624B只含三服务checkpoint目录。
- 主 DiT 目录当前16,476,000,256B allocated：data 7,965,532,160B、assets 7,775,244,288B、stock VAE 669,401,088B、代码/文档约60MB。Workspace可用空间最后采样为1,014,429,976,576B；df差异受共享写入影响，不直接归因单项。服务/GPU未检查。

- 最终Workspace顶层清单已检查：仅一个DiT相关目录`/root/Workspace/DiT`；ChipDiff和旧DiT备份均不存在。全局终验和3090部署压力/恢复测试仍待完成。

- 最新终态采样：`/root/Workspace` used2,573,448,036,864B、available1,013,801,005,056B(72%)；`/root/Workspace/DiT` 16,476,000,256B。train256链接目标已验证124,486张；原始训练图124,486张；WikiArt v35为5,000张；服务模型SHA与models.md匹配。4090服务状态未检查。

- 最终Workspace目录核对：顶层仅有`/root/Workspace/DiT`一个名称以DiT开头的目录；`xy`、`ChipDiff-main`、`DiT_clean_v5_20261128`、`DiT_archive_closeout_20261210`、旧S5和v35 source-part备份均不存在。最新df采样：容量3,779,302,944,768B、used2,557,323,313,152B、available1,029,925,060,608B（72%）；`/root/Workspace/DiT`16,476,000,256B；flux-full仅三个checkpoint(各身份SHA已复核)，data训练数据图像计数124,486+124,486，WikiArt 5,000。删除xy前统计123603普通文件、17641499520 logical/17965166592 allocated、1612未跟随symlinks；df变化属共享Workspace，不把1.625GB差额单独归因于xy。

- 最终检查确认 `/root/Workspace/xy` 已不存在；未触碰WEAVE及其它Workspace根目录。
