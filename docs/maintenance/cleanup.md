# 4090 清理记录与执行门

## 当前结论

截至2026-12-10，DiT是完成项目，按用户最终指令默认删除历史中间结果，仅保留训练数据、三份在线模型、stock VAE、推理STD、代码和精简文档。WEAVE及Workspace其它项目不在本轮范围。4090/3090进程、服务、GPU状态均未检查或触碰。D1c@1000权重丢失勘误继续保留。

唯一删除/替换明细见[cleanup_manifest.csv](cleanup_manifest.csv)，清单包含保留资产误删incident行。清理批次后必须复核父目录所有manifest条目，不能只依据用户的默认删除方向忽略`RETAIN`标注。只有DELETED/REPLACED/DEDUP状态的逻辑bytes用于清理范围统计；目录范围可能重叠，不等同物理净释放。QEMU generated build目标缺失，source/install和生成健康门已验证；独立根目录du降幅与候选尺寸相符。删除shell exit=1原因未知，历史窗口受共享写入影响，不据此推断当前物理净释放；当前终态以最新Workspace/DiT采样和manifest为准。

最新分口径目录采样2026-12-10 09:27 +08：Workspace容量3,779,302,944,768B、已用3,012,113,171,968B、可用575,532,236,800B；旧DiT逻辑315,783,980,306B / allocated324,136,280,064B；xy逻辑437,531,147,323B / allocated447,244,759,040B。每个根路径分别调用du，避免同次父子参数的硬链接去重扣减。QEMU build删除前df immediate available=575,003,631,616B；后df=575,536,500,736B (09:24)及575,532,236,800B (09:27)。父目录du logical/allocated差与候选尺寸相符；即时df净变化不代表本批实收。**更正：此前将allocated与逻辑大小混用、把`/xy`去重后剩余量122,273,723,177B当全目录总量，并据此声称约7.20GB并发增长；该解释和该xy总量作废。**S4 PID2395249、有效Tunnel PID2368908、7860 listener及本地HTTP200正常；最后批次真实生成通过，见progress。生产`/root/Workspace/DiT/assets/flux-full`allocated快照47,377,997,824B，旧`/root/Workspace/xy/DiT/assets/flux-full`路径不存在，两者不可混同。

旧archive_experiments与S5 closeout bundle已删除；原始指标结论和删除范围见方法结果与manifest。当前DiT唯一根只保留训练数据、三份服务checkpoint、VAE、STD、代码文档。

本轮确认删除：MOSS重复PNG/pyc、v54精确重复checkpoint、三份VAE重复step权重、eval1123两个重复CUDA tar与judge_inputs.zip、D编译缓存、glyph stripped训练辅助文件、公开DiT-XL/2-256权重、instskel20逐元素相同latents、HCSU乱码展开副本、重复metadata tar和eval1123不活动llama.cpp b12648 runtime树。llama目录逻辑文件1,150,642,038B、allocated1,150,767,104B，前后df可用空间增长1,150,779,392B且路径/进程身份门完备；删除后本地/公网真实生成通过。QEMU build 526,556,160B逻辑/540,061,696B allocated，目标现已缺失、安装运行版保留且本地/公网生成通过，但删除命令exit=1原因不可追溯，df窗口增532,283,392B受共享写入影响，精确物理回收不作认定。其余依据见manifest。保留多源评测、诊断权重、`gt_mask_w7_train.npy`、原始数据包与rescued逐步评测图。

旧`xy/DiT`、`DiT_old`和closeout副本已删除；唯一`/root/Workspace/DiT`约16.48GB，含训练数据、三服务模型、VAE、STD、源代码与文档。D1c@1000 checkpoint误删事实和指标保留在closeout文档及manifest；其旧二进制评测目录不保留。删除字节不把嵌套父子目录重复累计。

## 删除前后与安全门

每批迁移/删除需记录精确目录范围、逻辑字节、allocated大小与目标状态；按当前用户边界不查询或触碰4090/3090运行服务、进程或GPU。清理只作用于DiT相关路径，WEAVE及其它项目保持原样。


2026-12-09清理前基线为4090 `/root/Workspace` 总量3,779,302,944,768 bytes，可用294,583,074,816 bytes，inode使用率约5%。项目`assets/flux-full`约73GB。删除14个checkpoint后，`df`实测净回收25,918,068,736 bytes。另删除旧`std_glyph_latent.tgz`第二份重复归档117,897,683 bytes，`df`实测额外释放117,898,240 bytes。现阶段两项净回收合计26,035,966,976 bytes。此外删除可由保留输入和`tools/rebuild_latents_wz.py`确定性重建的`data/aux/aux_canny_latents_base_wz` 11个latent shard，逻辑450,120,054 bytes，`df`实增450,166,784 bytes。保留canny源PNG、base训练数据、v11/v12主线aux目录与重建脚本。

两个1205后训练臂和所有中间checkpoint已按完成项目规则清理；当前仅pair110终点保留为服务合同。受限范围内扫描3,414个源码、配置、脚本、文档和run文件未发现路径引用；`/proc` fd/map_files未发现打开引用；3090已知副本未找到。14个`.pt`长度合计25,918,146,144 bytes。删除前可用294,583,074,816 bytes，checkpoint删除净回收25,918,068,736 bytes。另删除旧仓库中一份SHA完全重复的标准字形压缩归档117,897,683 bytes，保留另一归档与两份完整解包树，`df`再释放117,898,240 bytes。两项净回收合计26,035,966,976 bytes。随后删除5.72GB的S5自包含发行压缩包，保留15,055项MANIFEST SHA验证通过的完整解压release树；`df`可用空间从326,132,207,616增至331,853,533,184 bytes，净回收5,721,325,568 bytes。保留每臂106k checkpoint以便复算独立诊断，同时保留每臂103k和110k完整N=200评测节点。marker、训练日志、resolved config、completion、诊断和原始eval证据均保留。

## 历史删除批次的审核规则

对manifest中每个候选单独完成以下检查并更新字段：

1. 在4090上再次确认绝对路径、文件大小、inode、link count和`.pt.done`身份。
2. 搜索该路径在run metadata、resolved config、训练日志、评测记录、部署配置、恢复脚本和本地文档中的明确引用。
3. 检查PID打开句柄、`/proc/*/fd`和`fuser`，确认没有活动进程使用。本轮不检查或触碰4090运行状态；以下检查清单是历史批次规则。
4. 判断该checkpoint是否有独立评测/诊断记录或继续训练恢复价值，引用是否已保存在manifest与研究文档。
5. 若仍有未回答的副本、恢复或研究价值问题，保持`UNKNOWN`。只有确认不再需要后，才能把该行改为拟处理状态并记录负责的清理批次。
6. 处理前后同口径采集`df -B1 /root/Workspace`、目标目录`du -sb`和inode状态。删除单个文件后精确记录释放字节，不能把文件逻辑长度直接写作实际空间回收。
7. 清理前后对4090的本地及当前公网健康端点做轻量请求。不要修改、停止、重启或移动服务依赖/Cloudflare tunnel。

本轮已完成部分限定范围资产的引用、句柄与副本复核并执行删除。manifest保留处理结果。4090旧`/root/Workspace/xy/DiT`按2026-12-10分口径复采为逻辑315,783,980,306B / allocated324,136,280,064B；其他项目与DiT资产仍有待复核项，不能把本次删除称作4090全资产清理完成。重复字形归档的SHA、删除状态及删除窗口见[`cleanup_manifest.csv`](cleanup_manifest.csv)中的`duplicate_std_glyph_archive`行。

## 当前保留资产

唯一 DiT 根中仅保留full100、Qwen-area115k、pair110三个模型；stock `sd-vae-ft-ema`、STD、代码和环境文件；训练数据位于`data/`与`assets/flux-full`中的CSV/latent/clean数据。其它完成项目模型、VAE9k、历史poster/eval输出均按用户completed-project默认删除。关键研究指标与删除事故在`docs/method/research/closeout_assets_20261210.md`、方法结果文档及manifest摘要中留一份简记。

4090上还运行其它项目任务，不能停止它们来腾出资源。3090四个已完成CPU评测watcher已按用户指示停止，结果/CSV/日志/锁保留。

## 后续汇总字段

清理批次、manifest行数、逻辑长度和紧邻df窗口已经逐行记录；最新整体df快照见progress，跨任务并发影响下不能将差值分配给本项目。所有未删除和未知项继续保留原路径与原因。




## 2026-12-09旧数据缓存批次（历史）

- 删除`/root/Workspace/xy/DiT/data/50k/shards_deform_v5`六个NPZ，共416,448,284字节。当前进程与配置未引用；`tools/cache_deform_shards.py`及模型、embedding、CSV、基础latent输入仍在，缓存可重建。4090 `/root/Workspace` 的df可用空间从331,853,533,184增至332,270,014,464字节，实测净增416,481,280字节。
- 将`exp-std/data/eval_real200_cache.pt`完全相同的324,476,463字节副本替换为相对软链接，保留历史调用路径。目标与规范副本`data/top10_style23/eval_real200_cache.pt`逐字节SHA256均为`bc78fe1acebcae54de789d2c51056d9c59884e9d7450ce3b90c3b3f74cb74eea`。df可用空间从332,270,014,464增至332,594,495,488字节，实测净增324,476,064字节。
- 此数据/latent范围不改动`UNIFIED_RAW`、`data/aux`、基础50k图像/latent、V18直接引用的四组增强STD shards，也不删除ramdisk `.disk_bak`恢复源。其他exp-std历史latent未通过“有保留来源与实验价值/可重建输入”的审查前保持原样；见manifest的现状记录。

- 删除`exp-std/data/shards_img_flux16`、`shards_std_flux16`、`shards_gtskel_flux16`的24个NPZ负载，共2,591,102,978字节；各目录`manifest.json`保留。三份manifest都记录38,583条、`scale=0.3611`、`shift=0.1159`与原始PNG路径。原始真迹/STD/7px GT骨架PNG、Flux AE、`tools/encode_flux_latents.py`、V63配置及对应完整评测表仍在；现存源PNG数量均为38,583。删除前`/root/Workspace` df可用332,594,495,488字节，删除后335,185,661,952字节，实测回收2,591,166,464字节；进程fd扫描无引用。
- 本批没有删除其他`exp-std/data`目录。保留理由/状态：`shards_gtskel_w7`、`shards_img`、`shards_std_w7`及固定eval shards是4ch历史训练/评测数据；`shards_img_aug`链接的`.disk_bak`是ramdisk恢复源；v18直接引用四组`data/50k/shards_std_aug_*`，因此在相邻范围保留；Calli-VAE的多个0.59–0.64GB latent变体编码定义不同且有对应历史VAE实验/运行结果，未证明可按相同编码状态重建前保留；`shards_img_aug5x`为历史增强数据专用目标，来源图资产未核实为完整可再生。Flux16固定eval与STD图片等小型评测输入保留。


## 2026-12-09 可再生字节码缓存批次（历史）

在 `/root/Workspace/xy/DiT` 内按目录名精确删除 559 个 `__pycache__` 与 `.pytest_cache`，共 3,225 个文件，逻辑长度 46,720,128 bytes，按块分配 53,981,184 bytes。逐路径确认 realpath 位于旧 DiT 根目录内；候选及其子文件没有符号链接或多硬链接。删除前扫描 `/proc` 中进程命令行、cwd、fd，未发现命中。排除了 `.git`、所有 Python venv、`bundlecheck` 活动发行树、`data/pretrained`、研究/评测缓存、模型和 checkpoint；scratch 研究资产未动。删除后候选缓存目录数为0。

`df -B1 /root/Workspace` 在删除前后分别记录：used 3,252,062,711,808 → 3,252,006,375,424 bytes；available 335,185,661,952 → 335,241,998,336 bytes；本时间窗可用空间增加 56,336,384 bytes。该窗口内另有其他清理代理并行工作，故只将候选本身的 53,981,184 allocated bytes归属此批，其余差值不单独归因。4090 S4 PID2395249及有效Quick Tunnel PID2368908保持原样；删除后本地与公网HTTP均为200。精确记录见 [`cleanup_manifest.csv`](cleanup_manifest.csv) 的 `cache_bytecode_pytest_20261209`。


2026-12-09 本地 `docs/1031/eval_imgs` 删除47个可与仓库规范相对路径逐SHA确认的重复副本（44 PNG + 3 CSV），逻辑长度共43,335,716 bytes。保留规范源图表和其余2,723张历史图片证据。逐路径、SHA见 [删除manifest](../1031/audits/eval_imgs_exact_duplicates_deleted.csv)。该删除不改4090或3090运行服务，也不表示其余历史图片可以删除。


旧S5 bundle已在完成项目收尾中删除；当前服务合同仅使用S4三checkpoint、stock VAE和serving STD。压缩包逻辑长度5,721,319,091 bytes；删除前后df可用326,132,207,616→331,853,533,184 bytes，实测净增5,721,325,568 bytes。本地/公网健康返回200，4090 S4 PID2395249与隧道PID2368908仍运行。精确登记见`cleanup_manifest.csv`的`s5_bundle_tar_20261209`。

2026-12-09重复rescue快照压缩包`/root/Workspace/xy/DiT/_rescue_small_20261105.tar.gz`已删除，SHA256为`59883e7068335b1200d9b1fa4234078747a3841dfea4d3a4754c789f31f8de4b`，逻辑长度482,023,585 bytes。删除前已用低优先级tar compare核对归档内容与`/root/Workspace/xy/DiT/_rescue_small_20261105`解压树一致；解压树及额外的`abc_20261031/abc_20261031/execution/runs/A/checkpoints/0020000.pt.done` marker保留，树内复核997个文件。无活动归档句柄或已知路径引用。df可用336,753,639,424→337,235,668,992 bytes，实测净增482,029,568 bytes；精确登记见`cleanup_manifest.csv`的`duplicate_rescue_small_archive`。

发行包与rescue包两项合计删除逻辑长度6,203,342,676 bytes；对应各自删除窗口测得的df可用空间增量合计6,203,355,136 bytes。两个解压树均保留，S5活动服务目录与4090服务/隧道进程未改动。


本批清理后在4090原公网入口完成真实生成：同一Gradio `session_hash` 内依次调用 `/_start_ar` 与 `/_poll_ar`，输入“飞”、王羲之/行、seed=20261209、8-step Euler、CFG=1、自动繁体，返回“已生成 1 字”及PNG URL。4090服务与隧道PID未变。

## 2026-12-10 D系预检与废弃分支checkpoint批次（历史）

只删除旧 `/root/Workspace/xy/DiT/assets/d_20261101` 下四个 `.pt`：`preflight/{D1,D2,D3}/run/checkpoints/0000040.pt` 和 `execution/runs/D1c/checkpoints/0001000.pt`。前三个是被正式D1/D2/D3运行取代的40步预检节点；**D1c@1000原先被误判为没有独立评测，实际中央评测存在，属于错误删除**。保留原 `.pt.done`、配置、身份、日志及中央评测/诊断小文件；未删除D1/D1b/D2/D3、GAR/GARL正式终点、K或P125主线边界。

**勘误与影响：**原run局部扫描只检查`evaluations/eval`，漏看中央目录`assets/d_20261101/eval/D1c_s1000/eval.json`。该文件明确绑定step1000 checkpoint；配套`DONE.json`记录100张PNG、逐样本CSV、protocol SHA `3a9e601a…f6f7a`，评测指标N=100、SSIM .59457、LPIPS .34621、InkIoU .28857、OCR top1 77.78。权重SHA `71fc533e…527b276`与保留marker匹配，但在已检查的assets、常见备份/rescue及3090服务根中没有逐字节副本；无法原样恢复，只能从父checkpoint重新训练以获得新权重。中央图像、指标、协议、DONE、配置、日志及身份记录仍完整。D1/D2/D3三个预检节点的completion也指向对应40步权重，但没有发现额外中央质量评测。

删除前四路径均为规范绝对路径、非软链接、独立inode且`nlink=1`；逐文件SHA256与原子marker的SHA、size、step一致，`/proc/*/fd`及`map_files`靶向扫描无打开引用。四文件逻辑长度合计 **7,877,954,580 bytes**，分配块合计 **7,877,976,064 bytes**。紧邻删除的`df -B1 /root/Workspace`：used **3,250,012,704,768 → 3,242,134,728,704 bytes**，available **337,235,668,992 → 345,113,645,056 bytes**，实测净回收 **7,877,976,064 bytes**，与候选块分配合计相同。精确逐文件记录见[`cleanup_manifest.csv`](cleanup_manifest.csv)中`xy_d_*_20261210`四行。

删除后使用`gradio_client`保持同一客户端会话，依次`submit(..., api_name='/_start_ar')`和`submit(api_name='/_poll_ar')`；本地和原公网入口都完成“飞鹭天地”、苏轼/行、seed=20261209、8-step Heun、CFG=1、自动繁体生成，最终状态均为“已生成 4 字 · 苏轼 / 行”，PNG可读且为1102×304 RGBA。原S4 PID **2395249**、原有效Cloudflare PID **2368908**未变，服务cwd仍是`/root/Workspace/DiT`。三份在线checkpoint仅核对stat和小marker，step/size/SHA身份保持full100、Qwen-area115k、pair110；未读取其权重或修改服务。该生成只证明线上服务仍健康，不改变D1c权重已丢失评测复算能力这一事实。

- `shards_img_aug5x`另删除26个NPZ共1,061,462,364字节；同源CSV的129,445条图片路径逐项存在，103,443张增强PNG、stock VAE和模式编码脚本保留。df可用335,692,165,120→336,753,639,424字节，净增1,061,474,304字节。目录原本没有metadata；来源CSV未动。

## 2026-12-10旧评测PNG批次（历史）

总控先完成4090本地与当前公网8-step真实生成“飞鹭天地”4字检查，结果通过，PIDs不变；本代理不再另测异步API。删除五个精确`eval_samples_ctrl`目录内19,085张旧PNG，共495,369,549逻辑字节，`df`可用345,113,645,056→345,643,061,248字节，净增529,416,192字节。每个CSV、summary/旧列summary副本、poster、保留checkpoint及`.done`均复核存在；PNG非软链、nlink=1且无进程打开句柄。保留34个代表文件原位，逐目录身份如下：

|目录（相对`exp-std/`）|删除PNG/逻辑bytes|保留代表|
|---|---:|---|
|`reeval/20261003-163412-v46-std-adaln4-top10-p1.0__0025000/eval_samples_ctrl`|615 /17,406,438|25k eval200：idx173“獨”低SSIM .3062，idx116“土”高SSIM .8236；G/GT/STD各2|
|`runs/eval_samples_ctrl`|3,794 /109,070,016|22.5k eval200：idx188“體”低SSIM .2681，idx87“卧”高SSIM .7993；G/GT/STD各2|
|`runs_AB/eval_samples_ctrl`|8,475 /206,040,192|5k idx177/115和100k idx43/128，G/GT/STD各4；聚合CSV跨run追加，样图只按路径/step/idx登记，不猜测单图checkpoint身份|
|`runs_purestd/eval_samples_ctrl`|5,791 /150,808,707|37.5k eval200fix：idx173“獨”低SSIM .3082，idx116“土”高SSIM .8180；G/GT/STD各2|
|`v54/eval/eval_samples_ctrl`|410 /12,044,196|5k eval200fix：idx177“體”低SSIM .2843，idx115“入”高SSIM .7313；G/GT各2|

`runs_5050`二进制和6,600张样图已删除；其V46点值和范围边界保留于`docs/method/research/closeout_assets_20261210.md`，不声称旧样图或checkpoint仍在。

- 删除三套Calli-VAE变体目录的48个NPZ负载：`shards_img_aug_calli_hffix_rsample` 642,207,492B、`shards_img_aug_calli_kl1e6_s12500_mode` 642,207,492B、`shards_img_aug_calli_topband_rsample_s1` 590,438,040B，逻辑长度共1,874,853,024B；三份`PROVENANCE.json`保留。前两套有VAE、CSV 77,823行、逐图路径和`tools/encode_aug_latents.py`，分别按sample/mode重建；V75的指标定义错误与V74负结果继续保留。第三套与保留源`shards_img_aug_calli_topband_rsample`的16个shard的ID/name逐项一致，provenance指定scale/shift变换；用fp16变换复核的最大绝对差为0.001953125。目标路径准确、非软链、每NPZ link count=1、活动进程FD扫描零引用。删除前df可用347,505,463,296B，删除后349,380,456,448B，实测净增1,874,993,152B；删除后服务真实生成复验由总控执行。

## 2026-12-10 aux/fame_e 与 50k 增强 latent 清理（历史）

移除了两套 fame_e 辅助 VAE latent：`data/aux/aux_canny_latents_fame_e` 与 `aux_skel_latents_fame_e`，每套44个NPZ、931,050,616逻辑字节，合计88个文件/1,862,101,232逻辑字节，分配块1,862,393,856字节。删除前把缓存内113,540个ID与`assets/train_fame3_e_full.csv`的PNG文件名逐项对照，两套均ID唯一且全匹配；CSV指向的PNG均存在，`tools/data/build_aux_latents_fame_e.py`及stock VAE保留。目标为真实目录、NPZ link count均为1，`/proc`进程命令行/cwd/fd无命中。4090 `/root/Workspace` df可用空间345,643,061,248→347,505,463,296字节，净增1,862,932,224字节。

移除了`data/50k/shards_std_aug_{el1,el2,aff,drp}`四套 latent，共24个NPZ、逻辑1,384,118,344字节，分配块1,384,169,472字节。每套缓存的50,786个唯一ID与`assets/train_50k_v2_fixed.csv`完全一致，保留的对应增强PNG也各50,786张并ID全覆盖；基础`std`图、四套增强PNG、CSV、stock VAE和`_sync_work/build_skel_aug_shards.py`均保留。活动进程、符号链接和多硬链接扫描无命中。重建只需将保留PNG按现有stock VAE posterior-mode/SF 0.18215编码；不依赖重新抽样生成增强PNG。4090 df可用空间349,380,456,448→350,764,642,304字节，净增1,384,185,856字节。两次df窗口分别记录，期间有其他代理并发清理，因此逐批只归因于该事务的df净增；每批细项见`cleanup_manifest.csv`。

另外删除`data/aux/aux_canny_latents_sym`、`aux_skel3_latents_sym`、`aux_canny_latents_v8`、`aux_skel_latents_v8`、`aux_skel3_latents_v8`五套旧辅助latent，99个NPZ、逻辑2,094,863,886字节、分配2,095,181,824字节。sym缓存85,155 ID与`train_fame3_sym_full.csv`全匹配，v8缓存28,385 ID与`train_fame3_clean_v8.csv`全匹配；对应PNG全存在。配置与历史结果保留在`assets/registry/configs/`及实验台账，源PNG/stock VAE保留；脚本的Canny阈值50/150、骨架膨胀、posterior-mode及scale 0.18215记录了重建步骤。真实路径、link count及`/proc`引用核查均通过。df可用空间350,764,634,112→352,859,836,416字节，实增2,095,202,304字节；按本批共享事务核算，不按单目录重复计df差。清单细项见`cleanup_manifest.csv`。

2026-12-10 本批Calli latent及五个eval_samples PNG清理完成后，在4090本地和当前公网Quick Tunnel各执行“飞鹭天地”真实生成。书法家王羲之/行、seed20261209、8-step Heun、CFG=1、自动繁体；两端最终均为“已生成4字 · 王羲之 / 行”。本地端到端0.593秒，公网3.554秒；返回PNG可读，1102×304 RGBA、126,448字节。随后本地GET `/`=200/0.014秒，公网GET `/`=200/0.601秒。S4 PID2395249、Cloudflare PID2368908及7860监听PID不变。测试使用`gradio_client`同一客户端会话，start后轮询至明确完成状态。


## 2026-12-10 完成项目最终收敛

唯一`/root/Workspace/DiT`：16,476,000,256B allocated；Workspace顶层仅此一个DiT目录。flux-full保留训练数据和3个服务checkpoint，5,553,946,624B allocated；clean_v5数据、WikiArt 5k图集分别在DiT/data。stock VAE与STD保留。删去了legacy_s5、closeout archive、legacy96/final random评测结果、VAE9k和其它历史run家族。精确范围见manifest最近新增的`workspace_*`记录。
