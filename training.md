2026-12-01 02:38 CST（**flux-full 双机最新状态**）：3090 `S4_top8_flux_full_100k` 实测 86,920/100,000，最近 0.8055 step/s；GPU 100%，显存 13,205/24,576 MiB。按剩余步数/近期吞吐估算余约 4h30（ETA 约 07:08，不含落盘和最终评测）。最新发布权重 85,000；85k CPU EMA eval200fix n=200 完成：SSIM 0.526332 / LPIPS 0.430927 / Ink-IoU 0.251756 / skeleton-IoU 0.017009 / frag 1.988332 / soft ink 0.895598；汇总 code_rev=unknown。与 82.5k 变化小且方向混合。训练 PID 64485、续训管理 PID 64484、CPU watcher 64896 存活。4090 native512 中间目录不存在；02:22 复核 256px 全量 124,486 张仍在、工作区可用 532 GiB、GPU 0%。详见[12-01 归因报告](docs/1201/README.md)及[完整研究报告](docs/1201/RESEARCH_REPORT.md)。
- 历史快照（2026-11-30 17:22）：T3 重启后确认续训进程与 CPU 评测正常；当时训练为 60,010/100,000、0.8004 step/s。此记录留档，不代表当前状态。
- 3090 `S4_top8_flux_full_100k`：step 60,010/100,000，fm 0.1982，0.8004 steps/s，训练 PID 64485、续训管理 PID 64484 均存活；仍是 13:53 启动的原进程。GPU 100%，显存 13,205/24,576 MiB。按当前吞吐余 13.88h，预计 **12-01 07:15** 达 100k。
- 最新发布 checkpoint：`assets/flux-full/runs/S4_top8_flux_full_100k/checkpoints/0060000.pt`，1,851,288,137 bytes，已有 `.pt.done`。CPU watcher PID 64896 存活；57.5k eval200fix n=200 已完成（SSIM 0.5140 / LPIPS 0.4381 / ink-IoU 0.2487 / frag 2.0208）。
- T3 取消的是本地 SSH 包装任务，远端已脱离会话。此次仅核实状态，未重传代码、重复启动训练或评测，也未改动配比。实时快照：`assets/progress_flux_full_restart_check_20261130.json`；当日登记：`1130.md`。

2026-11-29 12:50 +0800（**双机实时核查：3090 训练 63.46%，4090 清洗 69.60%**）：

2026-11-29 20:12（**pure-clean 50K 完成；flux-full 124k 训练启动；4090 全量清洗完成归档**）：
- **`S4_top8_pure_clean` 正常跑完 50,000/50,000**：fm 0.1526，completion.json stopped=false，终点 ckpt 0050000.pt sha256=a2c5e50d…a911。全程 0.822 steps/s。
- 4090 全量清洗完成（DONE.json 124,486/124,486）。用户指令：只要 256，不要 512。4090 端 native512 tar 已删；本地 J 盘 `DiT_archive_4090_20261129/` 存 `train256_full.tar`（5.89 GiB，sha256 c2a5860e…f46）。**本地 J 盘残留约 19 GiB 的 `native512_full.tar` 半成品删除被审批策略拦截，需用户手动删除**。
- 256 tar 推 3090（sha 一致），解包 `assets/flux-full/train256/`（124,486 张，6.1 GiB，flux_*/new_* 前缀命名）。
- **`assets/flux-full/` 数据集构建**：train.csv 124,486 行（sha 89819ae7…cbe，源 = V5 final2 全量 csv），9 槽位（颜真卿/楷 35,921 最多、宋徽宗/楷 1,980 最少）、4,067 字；ink 均值 0.209，无空白图，56 张高墨量已记录（audit.json）。latent 编码完成：124,486 行 / 13 shards，~114 img/s，约 18.6 分钟。
- **`S4_top8_flux_full` 已启动**：S4 配方 scratch、max_steps 50,000、lr 6e-5 / batch 512 / seed 90、compile on、pair_fraction=0（与 pure-clean 同配方同预算，数据 68k→124k 全清洗对比）。20:08 起 step 70，0.74 steps/s 爬升中，显存 13.5 GiB，GPU 99%。**按 0.82 steps/s 稳态 ETA ≈ 11-30 13:00**。
- 三线对比关系：V4/V5（124k 原始脏数据）、pure-clean@50k（68k 全清洗）、flux-full@50k（124k 全清洗）。

2026-11-29 16:30 +0800（**双机实时进度刷新 + 40k 评测完成**）：
- 3090 `S4_top8_pure_clean`：**42,430/50,000（84.9%）**，fm 0.1711，0.8243 steps/s；PID 51422 存活，GPU 100%，显存 13,477 MiB。预计 **19:00** 到 50k。
- 40k CPU EMA eval200fix n=200 已完成（16:07，耗时 1762s）：SSIM 0.5165 / LPIPS 0.4403 / ink-IoU 0.2424 / frag 1.7056 / hole 0.0430。对 30k：SSIM、LPIPS 继续小幅改善，ink-IoU 持平微降，frag 1.565→1.706 继续上升。
- 4090 Klein 清洗：**112,024/124,486（90.0%）**（journal 行数），status 112,000 一致，PID 1946442 存活。1.934 img/s，GPU 100%，显存 13,145 MiB。余 12,462 张，预计 **18:17** 完成，DONE.json 尚未产生。输出 native512 21 GiB + train256 5.6 GiB；卷余 147 GiB，足够。
- 未修改、暂停或重启任一任务；4090 新产物未并入 3090 训练集。快照 `assets/progress_20261129_1629.json`。

2026-11-29 12:55 +0800（**双机实时进度刷新**）：
- 3090 `S4_top8_pure_clean`：**31,960/50,000（63.92%）**，fm 0.2029，0.8253 steps/s；PID 51422 存活。GPU 100%，显存 13,477/24,576 MiB。按当前吞吐余约 6.07 小时，预计 **19:00** 到 50k。
- 最新发布 checkpoint 30k（`.pt.done` 已有）；30k CPU EMA eval200fix n=200 已完成：SSIM 0.5111 / LPIPS 0.4423 / ink-IoU 0.2435 / frag 1.5646。对 22.5k 的三项结构/相似度指标小幅改善，frag 继续上升，仍是指标权衡。CPU eval watcher PID 54152 存活；两条历史 V4/V5 CPU watcher 也仍在运行，3090 训练实际吞吐保持 0.825 steps/s。
- 4090 Klein 清洗：**87,096/124,486（69.97%）**，journal 行数一致，PID 1946442 存活。1.912 images/s；GPU 100%，显存 13,145/24,564 MiB。余 37,390 张，预计 **18:21** 完成，DONE.json 尚未产生。输出约 native512 17 GiB + train256 4.4 GiB；所在卷可用 153 GiB，按现有线性增长估计还需约 9.2 GiB，当前空间足够。
- 未修改、暂停或重启任一任务；4090 新产物仍未合并入 3090 当前训练集。完整实测快照 `assets/progress_20261129_1255.json`。

- 3090 `S4_top8_pure_clean`：31,730/50,000，fm=0.1993，0.825 steps/s；主进程 PID 51422 存活，日志距查询 11 秒。GPU 100%，整卡显存 13,477 MiB（13.16 GiB）。余约 6 小时 9 分，按日志吞吐预计 **11-29 18:59** 到达 50K（估算，未完成）。
- 最新已发布权重 `checkpoints/0030000.pt`，1,851,285,577 bytes，`.pt.done` 存在；仅检查文件大小与已有发布标记，未重新计算哈希。15 个 checkpoint 共 25.86 GiB，训练仍在继续。
- 最新 CPU EMA 评测 **30k，n=200，已完成**：SSIM 0.5111 / LPIPS 0.4423 / ink-IoU 0.2435 / frag 1.5646。22.5k→30k：SSIM 0.5067→0.5111、LPIPS 0.4448→0.4423、ink-IoU 0.2387→0.2435，但 frag 1.3558→1.5646，不能称为全面改善。eval200 曾参与调参，仅作诊断，不作为独立最终测试；此前“清洗方向有效/终点必然超过 V5”的表述证据不足。
- CPU watcher PID 54152 存活，当前 30k 已完成（200/200），等待更新 checkpoint；该 watcher 只取最新完整权重，**不自动补齐历史每个里程碑**。
- 4090 Klein：86,648/124,486，剩 37,838；journal 行数与 status 一致、距查询 1.7 秒，worker PID 1946442 存活。1.929 img/s，GPU 100%，整卡显存 13,145 MiB（12.84 GiB）。余约 5 小时 27 分，预计 **11-29 18:18** 完成；DONE.json 尚未产生。batch 8 / regional compile / prefetch 8 保持运行。
- 4090 后续产出尚未并入当前 3090 训练集；本次仅读取状态并更新登记，未重启或更改训练、清洗配置。原始快照：`assets/progress_20261129_1249.json`（采样时间为 12:50）。

2026-11-29 10:50（**pure-clean 训练过半；22.5k 首个评测达标；4090 清洗恢复**）：
- `S4_top8_pure_clean` step 25,860，**0.825 steps/s 稳定**（较启动 0.78 提升），fm 0.220，显存 13.5 GiB，GPU 100%。ETA ≈ 11-29 20:30（50K）。
- 22.5k CPU eval（eval200fix n=200）：**ssim 0.5067 / lpips 0.4448 / ink_iou 0.2387 / frag 1.356**。参照：V4 终点 40,672 = 0.5092/0.4431，V5 终点 60,672 = 0.5211/0.4304/1.172。scratch 45% 预算即接近 V4 终点，清洗数据方向有效。
- CPU eval watcher 挂起（nice 19 + taskset，不干扰训练），将继续滚动评测 25k+ ckpt。
- 4090 flux 清洗恢复运行：journal 断点续跑，68,384 → 68,592+，1.8-1.9 img/s，ETA ≈ 19:00 完成 124,486。

2026-11-29 02:12（**✅ pure-clean S4 scratch 预训练启动（3090）**）：
- 新 clean 集 `assets/top8_pure_clean_20261129/`：68,384 行 = 57,170 张 Klein 清洗图（4090 产出，tar 中转逐文件 sha 0 差异）+ 11,214 张原 top8 flux；train.csv sha 7903a949…f5a，3,693 字，9 槽位全覆盖。latent 缓存完成（复用 flux 11,214 + 编码 57,170，8 shards，~508s）。
- **训练已启动**：`S4_top8_pure_clean`（`tools/pure_clean_v6/`），S4 配方 scratch、max_steps 50,000、lr 6e-5 / warmup 1500 / batch 512（micro 256）/ seed 90、pair_fraction=0、compile on、style_matrix repr=2/inj=1。运行目录 `assets/top8_pure_clean_20261129/runs/S4_top8_pure_clean/`。
- 实测（02:11 快照）：step 150，fm 1.617，**0.78 steps/s** 稳定，显存 13.5 GiB / 24 GiB，GPU 100%。**ETA ≈ 17.8h，预计 11-29 20:00 前后到 50K**。
- 按用户指令移除运行时哈希校验：cache.py load_image 指纹 assert 已删（远端已同步），prepare.py pixel_fingerprint 仅存元数据，训练/编码路径零校验。

2026-11-29 01:1x（**✅ 3090 V5 清洗数据续训完成；4090 Klein 清洗 53.2%**）：
- **V5 `S4_top8_clean_v5` 正常跑完 60,672/60,672**（resume V4@40,672 +20k，LR restart 峰值 3e-5），completion.json：checkpoint 0060672.pt，sha256=0a81aced…ce1377，全程 24,532s（6.8h，0.815 steps/s），stopped=false 非中断完成，完成时间 ≈11-28 21:15。
- 终点 eval200fix（CPU EMA，n=200，灰度 GT）：ssim 0.5211 / lpips 0.4304 / mse 0.769 / ink_ssim 0.3994 / ink_iou 0.2718 / skel_iou 0.0171 / frag 1.17 —— 相比 V4 终点 40,672（ssim 0.5092 / lpips 0.4431）继续小幅改善。**eval200 已参与配比调参，仅为训练诊断口径**；60,672 的 FID/KID 待增量重算（Inception 特征有缓存）。
- 3090 GPU 已空闲（0%，15MiB）；V4/V5 两个 cpu_eval_watch 仍在挂机。
- 4090 Klein 清洗运行中：**66,192/124,486（53.2%）**，1.927 img/s，剩余 8.40h，**ETA ≈ 11-29 09:38**（01:13:57 +0800 快照）。DONE.json 未写；峰值 9.32/10.58 GiB，regional compile 正常。

2026-11-19 00:1x（**✅ Klein 后训练 P0–P5 队列全部完成**，96 GPU1，总用时 ≈9.2h 纯计算）：
- P1 pt_A 2.9h → P2 pt_A0 2.9h → P3 pt_B 2.3h（0.61 steps/s，图像分支 −37%）→ P4 Enhancer 1.5h
  → P5 评测。**11-17 03:02 P5 途中 pod 再次重启杀掉 tmux**（P5 产物已落盘但 marker 未写）；
  11-18 16:02 UTC 重拉队列，marker 跳过 P0–P4、评测 done-key 跳过重采样，102s 收尾
  `queue_complete`（六枚 marker 全落盘）。
- **eval_test200 四臂（n=200，Heun50/CFG1/seed90，vs 灰度 GT，横向可比）：**
  base@30k: ssim 0.5120 / lpips 0.4502 / ink_iou 0.2606 / frag 4.77；
  pt_A0(GT对照): 0.5164 / 0.4493 / 0.2534 / 4.75；
  **pt_A(Klein-GT): 0.5213 / 0.4392 / 0.2612 / 3.98（ssim/lpips/ink_iou/frag 全面最优）**；
  pt_B(感知FM): 0.5179 / 0.4488 / 0.2524 / 4.80。
- **Enhancer 交叉测试**（200 对/臂）：ssim 四臂全部 +0.018~0.020（0.530–0.536），ink_iou 微升
  （pt_A_enh 0.2717 最高），LPIPS 一致 +0.049、ink_pred 0.19<gt 0.229 —— 变干净但偏离 GT 分布，
  收益跨模型迁移成立。
- 读数：A 臂改善主要来自 Klein 数据本身（A0 对照排除了"多训 10k 步"解释）；B 在 5k+10% 预算下
  聚合指标不动，笔锋留盲评；C 迁移成立、推理末端可用。盲评板
  `assets/klein_posttrain_20261117/eval/boards/`（4 组匿名对比+reference_grid），待人工盲评。
- 磁盘：pt_A/pt_A0/pt_B 各留 0037500+0040000（或 032500/035000），更旧在 /dev/shm；
  根盘余 85G。30k 基座本地副本 `M:/DiT/rescue_96_20261117/`。

2026-11-17 07:2x（**巡检：P2=pt_A0 完成，P3=pt_B 运行中**）：
- **P2 pt_A0（GT 对照）✓ 到 40,000**：fm 终值 0.0203（尾段 0.018–0.020），10,445s（2.9h，0.96 steps/s），
  边界 ckpt 0040000.pt 落盘（janitor 同政策）。两臂同规格 10k 续训完成：A(Klein) fm 0.057 vs A0(GT) 0.020，
  差异留待 P5 eval_test200 判定。
- **P3 pt_B（感知 FM）运行中**：step 31,610/35,000，**0.61 steps/s**（VAE 图像分支开销 -37%，符合预估），
  fm 0.0215（GT 主目标不受扰动），感知分支 ink=0.036/grad=0.017/low=0.010/mass=0.0025，
  预算 weight=0.0216（每 500 步重校准到 FM 梯度的 ~10%），峰值显存 40.2 GiB（<48G ✓）。
  P3 ETA ≈1.6h，其后 P4=Enhancer。

2026-11-17 05:2x（**巡检：P1=pt_A 完成，P2=pt_A0 运行中**）：
- **P1 pt_A（Klein-GT）✓ 到 40,000**：fm 终值 0.0566（起点 0.276），10,437s（2.9h，0.96 steps/s），
  边界 ckpt 0040000.pt 落盘（磁盘保留 0037500/0040000，0032500/0035000 已 janitor 挪 /dev/shm）。
- **P2 pt_A0（GT 对照）运行中**：step 32,220，fm 0.0234（与基座 binary run 同期水平一致，GT 续训稳定），
  0.96 steps/s。队列 fail-fast 无任何中断，根盘 113G。P2 ETA ≈2.3h（→40,000），其后 P3=pt_B。

2026-11-17 01:40（**96 Klein 后训练 P0–P5 队列上线，GPU1 串行**）：
- **S4_scratch 崩溃记录补录**：11-15 19:04 UTC 止于 step 23,440（DataLoader worker 被 SIGTERM、
  tmux server 同死，疑平台级）；边界 ckpt 0022500 完好。同日 binary 修订后从头重训的
  **`S4_binary_scratch` 止于 32,564（graceful）**，0030000 完整——后训练统一从它分叉。
- 96 夜间发生 SSH 公钥失效（pod 重启非重建，数据全在），已补 key 恢复；详见 [1117.md](1117.md)。
- **tmux `posttrain`（GPU1 专用）串行队列运行中**：P1=pt_A（Klein-GT 10k，→40,000，step 30,170，
  0.91 steps/s，fm 0.276→0.169）→ P2=pt_A0（GT 对照 →40k）→ P3=pt_B（感知 FM →35k）→
  P4=Enhancer（15k updates）→ P5=统一评测+盲评板。ETA ≈11.7h < 18 GPU·h。
  日志 `assets/klein_posttrain_20261117/logs/queue.log`；每 run `console.log`/`train.jsonl`。
- GPU0 留给 zlt（supervisor 自动拉起 ~1.2G，不动）；队列预检 GPU1 ≥40G、根盘 ≥20G，fail-fast 可续。

2026-10-30 00:45跨会话进度汇总：48的S5已到85,000步（train.jsonl实读），187字×3seed终评待确认；4090侧00:26后SSH入口超时，S0以19:22核验的56.7k/85k为准。本轮matrix64旧计划50k矩阵8臂全部完成评测（S0 0.6027最高、S8 0.6001次之、全距0.016），J0–J3延长按10-28 22:28第二代方案有意终止于J0@11,654。48关键权重18.6GiB已于10-28 12:42完整备份至本地。以下各条目保留。

2026-11-15 15:00：**96 双 4090 48G 新 8 书家训练交接文档** → [HANDOVER_20261115_96_new8.md](docs/HANDOVER_20261115_96_new8.md)。
当前 S4 架构从头训正在 tmux `new8train` 运行（step 180/50k，GPU0 ~25GiB），原始全量数据已在 J 盘 `ALL DONE`，96 根盘剩 14G 需定期挪旧 ckpt 到 `/dev/shm`。本页细节以交接文档为准。

2026-11-15 16:55（**new8 协议修订 + 评测集建立 + 推理评测进行中，96**）：
- **评测集已建**（`assets/new8_20261115/eval/`）：`eval_seen.csv` 225 行（训练对内 held-out 抽样，复现口径）；`eval_unseen.csv` 438 行（**8 个训练中不存在的 (书家,书体) 组合**：王羲之/欧阳询/颜真卿/黄庭坚_行、苏轼/黄庭坚_楷、米芾_楷、怀素_行、宋徽宗_行，GT 为 UNIFIED_RAW 真实书迹图，已传 96 `data/new8_eval/imgs/`）。隶书组合因无 STD 覆盖全部排除。
- **隶书槽确认死亡**：train.csv 中 raw script_id=11 行数=0；全量数据该 8 书家仅 16 张隶书且无 STD。**已改 spec `num_scripts` 4→3**、font_remap/script_names/summary 同步删除隶；待重启生效。
- **草书 STD 可升级**：从 4090 传入 MaShanZheng（真草书）+ LongCang（行草）字体；实测 2,143 个草书 (script,char) 中 1,469 可用草书字体（其余仅 simkai 楷体兜底）。`tools/rebuild_std8_cursive.py` 只重建 script_id=8（0/3 字形不动），待旧评测跑完、旧训练停止后执行。
- **推理评测**：GPU1 tmux `new8eval` 对 ckpt 100/500/1000/2500/5000 × seen/unseen 两面板跑 `tools.f_20261101.eval_arm`（--skip-writer，OCR 模型 dugang_ft_ext.pt+vocab 已传 96）。首个 smoke（2500/seen）：SSIM 0.438 / LPIPS 0.597 / frag 3.54，生成非空白，管线可用。
- **训练已于 09:23 UTC 重启**（tmux `new8train`，新 run `runs/S4_scratch/`）：旧 run（止于 step 8721，fm 0.19）已挪 `runs/S4_scratch_r1/` 存档。新 run 实测 `num_scripts=3`、batch 512/256、同 seed 同 fm 起点 2.225，50k 步 ETA ≈14h。草书 STD 已重建（MaShanZheng 1469 + simkai 674）。
- **infra 基准结论**：batch/microbatch/compile 四组实测，512/256 是单卡甜点（~505 样本/s）；1024 无收益、compile 更慢。用户决定 GPU1 留空不跑第二臂，DDP 未做。
- **待办**：新 run 期间可用 `eval_seen.csv`/`eval_unseen.csv` + `tools.f_20261101.eval_arm --skip-writer` 在 GPU1 持续评测（OCR 资产已在 96 就位）。

2026-11-15 18:20（**S10-cali-BW decoder 蒸馏已开工，96 GPU1**，方案见 [VAE.md](VAE.md)）：
- 全量清洗集 393,486 张已在 96 `data/unified_raw/`（含 meta）。`tools/vae/s10_cali_bw/` 已实现并部署：prepare（划分+缓存）→ P0（384 张书法 Taylor 校准剪枝 [64,128,192,256]、单通道 conv_out 亮度合并）→ P1 4k/P2 12k/P3 4k 串行训练 → eval/export。
- 数据划分已定：train 385,294 / val 4,096 / test 4,096（12 书体各≥64，内容哈希不跨集；new8 两个 eval CSV 的 663 个 img_id 强制入 test 防污染）。`is_inverted` 已实测：反白=白字黑底（均值 177<201），m=g 口径成立。
- 缓存契约：`latents_f16.bin` 存 quant_conv 均值原始 latent（=DiT stored/0.18215，shift=0），post_quant_conv 可训练不缓存；图像 u8 mmap 25.8GB。
- 进行中：tmux `s10prep` 跑 latent 编码（bs256，GPU1 ~38GB/100%，~170img/s，ETA ~35min）。训练阶段未启动；microbatch 探测已改为从 effective_batch=64 起跳、按真实 loss 图（含 LPIPS@512）探测 OOM 减半，目标吃满 ~40GB。
- 待办：prepare 完成后 tmux `s10train` 跑 `run`（p0→p1→p2→p3→eval→export）；P3 λ 由一次梯度范数标定（edge 20%/hf 5% 预算）；baseline（原版 SD decoder 同 val）与 bench 待跑。

# 训练进度

2026-11-02 11:55（**P0→S4 三阶段串行训练已拉起（S4-W 进行中）**）：

按方案串行执行：S4-W(3k) → S4-FM(35k) → S4-Tail(≤10k)。
**先修正了两处方案与实测不符的前提**（详见 [P0_TO_S4_MIGRATION.md](docs/1031/P0_TO_S4_MIGRATION.md)）：
P0 实为 **repr=2 / injection=3（I3）**，不是表格假定的 I1；且 **I1 与 I3 参数名集完全不相交**。
经确认接受「保 R2、丢弃 18 个 I3、I1 全新初始化」。S4 真实配置已从 spec 确认：**R2/I1, num_writers=10**。

**(a) 迁移能力（唯一必须新增的关键项）已完成并逐张量验证：**
`initialization='partial'` 分支接入 `common.construct`；`tools/p0_s4_ft/partial_transfer.py`。
实测 P0 50k EMA → S4 架构：**backbone 333/333 字节相同、R2 18/18 字节相同**，
max|diff|=0.000e+00；16 dropped(I3)、12 fresh(I1)；两个 writer 表 48→11 行按源行均值+扰动播种。
契约可逆：每个张量要么 TRANSFER/DROP、要么 TRANSFER/FRESH，**无法归类即抛错**。
9 项单测（`tests/p0_s4_ft/`）。

**(b) 拉起过程中撞到并修掉的 3 个真实 bug：**
1. **`freeze_backbone` 是全冻结** —— 连 R2/I1 一起冻，backward 直接报
   `element 0 of tensors does not require grad`。新增 `train_scope` 前缀白名单，
   现 **331 冻结 / 28 可训练**（仅 R2+I1+writer 表）。
2. **`skip_fm=True` 会跳过前向**，风格分支拿不到梯度。S4-W 必须保留 FM，
   靠 `train_scope` 而非 `skip_fm` 限制范围；已加断言防止「可训练却 skip_fm」。
3. **EMA 与 milestone 采样原本绑在 `freeze_backbone`** 上 —— 会让 S4-W 的 EMA 停在 P0。
   已改为绑 `generator_trains`（按实际 requires_grad 判定）。

另修 `partial_transfer` 的 **CPU/CUDA 混用**（`--device cpu` 干跑测不出，GPU 上才炸）。

**(c) 两道 GPU 前闸门均 PASS：**
- 闸门1 迁移精确性：333/333 + 18/18 字节相同。
- 闸门2 初始化前向：null-writer 相对变化 **48.79%**、cosine **0.887**，通过阈值。
  **但我不接受「48.79% 通过了就算」**，做了归因（`check_init_attribution.py`）：
  把 writer 行钉回 P0 的对照组仍有 **44.38%** —— 而该组**也含随机 I1**。
  I1 尾部卷积 std=1e-3，其自身 delta 应是 1e-3 量级，**比实测小三个数量级**。
  故这个 44% **不是 I1 在乱来**，而是**被移除的训练好的 I3 修正量**，
  即换架构已接受的代价；cosine 仍 0.904 说明方向保持、变化是偏置项。
  两个观察者都该记着：**粗阈值通过 ≠ 已解释**。

**(d) 冒烟 20 步通过后正式拉起**：S4-W 3000 步，2.45 steps/s，
FM 0.512→0.335、grad_norm 13.4→0.28（已不触发裁剪）、峰值 14.1 GiB。

**(e) 尚未做**：S4-W 尚未跑完；S4-FM/Tail 未开始；检查 #3（Writer 有效性）与 #4（契约落盘）待做；
J2/J3 分叉未实现。

2026-11-02 09:05（**A/C/B 收敛对照完成：纯重建(A)已足够，墨量项(C)有害，拓扑项(B)无独立贡献**）：

按用户的三对照设计跑完（同样本/同初始化/同优化器/**相对收敛判据**，各臂 464–517 步停）。

| 组 | A 纯重建 | C +墨量 | B +clDice |
|---|---|---|---|
| worst20 frag | 9.088→**1.688** | 9.088→6.286 | 9.088→**1.612** |
| worst20 **墨量保留** | **0.999** | 0.847 | 0.941 |
| random20 frag | 1.090→**1.199** | 1.090→**3.405** | 1.090→1.344 |
| random20 **墨量保留** | **0.998** | 0.808 | 0.945 |
| round-trip | **0.0061** | 0.0081 | 0.0209 |

**关键逐字配对：**
- **B vs A：−0.076 ± 1.359（11/20）→ 噪声。拓扑项无独立贡献。**
- **C vs A：+4.599 ± 4.569，C 仅胜 2/20 → 墨量校正明确有害。**

**(a) 用户的判断成立**：「A 能修复大量断笔就不必急着引入复杂结构损失」——
A 把 worst20 从 9.088 降到 1.688，且墨量保留 0.999、round-trip 最稳。

**(b) C 有害的机制被墨量保留率直接测到**：C 把墨量压到 0.847/0.808，
同时随机字 frag 从 1.090 **恶化到 3.405**、component_excess 升到 0.75 ——
**靠削墨「改善」块数，既没修好也丢了笔画**。验证旧 SkelNet 教训。

**(c) B 的代价**：round-trip 是 A 的 **3.4 倍**（0.0209 vs 0.0061）、墨量低 6%。
clDice 换来的 frag 改善以**偏离正常 latent 流形**为代价，不划算。

**(d) 两处旧数字作废**（均来自极性 bug）：random20 的 **1.567** 与 B 的 **1.076**。
A 在 random20 上实际只从 1.090 到 1.199、墨量 0.998 ——
**用户提醒的「是否牺牲正常字」在 A 上没有发生。**

**(e) 对 P1 的直接结论：λ 应基于纯 L1 + LPIPS，不加墨量项、不加 clDice。**
与已实现的 `simple_image=True` 一致（当前只用了 L1，未加 LPIPS 权重 —— 见下）。

新增 [docs/1031/ABC_INVERSION.md](docs/1031/ABC_INVERSION.md)。

2026-11-02 08:44（**P1 方向调整：图像域重建监督；命名更正；极性测试固化**）：

用户提出 P1 应优先测「图像域重建监督能否改善 U-Net」，而非继续设计拓扑 Loss。
**三处提醒全部采纳**，并据此改了实现与命名。

**(a) 命名更正（我引入的问题）。** `topology_split` 原字段名 `over_frac`/`merged_frac`
把「连通块数偏移」直接读成「破碎」/「粘连」，**过度断言**：
块数偏多也可能是多余墨点，偏少也可能是**缺笔（擦除）**。
已改为中性名 **`component_excess` / `component_deficit`**（旧名保留为别名），
docstring 明确列出「偏多/偏少各自可能的多种真实成因」，
并写明**实际断笔与粘连需另做定位诊断**。
另新增 **`ink_retention()`**：擦除会降低块数与 frag、伪装成修复，
故**凡以 frag/topology_split 验收，必须同时报墨量保留率**。

**(b) 极性测试固化（4 项，`tests/eval/test_ink_polarity.py`，9 项全通过）。**
墨迹极性已**三次**静默出错，仅检查「mask 非空」不够（反相但非空的 mask 能通过）。
现测：全白→墨概率≈0、全黑→≈1、软硬 mask 方向一致、
人工断笔/粘连/擦除各自使指标朝正确方向移动。
**该测试当场抓出第 4 个同类 bug**：`ink_prob` 对 HWC 输入用了 `mean(1)`
（应在 `dim=1` 前先 permute，否则在**图像行**上求均值并产出错形状图）。

**(c) P1 已实现（`P1` arm），预检通过，未启动。**
L = L_FM + lambda * L_image(D(z_hat), x_GT)
冻结 VAE、解冻 U-Net、图像 L1 **穿过冻结 Decoder** 回传；**无 DINO/Gram/clDice/edge**。
与 GARU 的关键区别：**P1 冻结 Decoder**，故唯一能动的是生成器，**因果可归因**。

`check_spec_init.py` 预检：**368 tensors, max|diff|=0.000e+00**（`transfer_style=True` 生效，
未重蹈 D1/D2/D3 随机风格分支）、**trainable 362/365**（生成器确已解冻；GAR 是 0）。
λ=0.05 为占位，**必须由梯度审计决定**（|g_img|/|g_FM| 目标 5–20%、并查 cos 夹角；
强负相关=与 FM 对抗=模糊与多样性下降的机制）。

**(d) 一个我明确没做的事（诚实记账）。** `grad_audit_p1.py` 我写了但**没跑通**：
它需要真实 writer/script/STD 条件，而这必须走训练器数据路径；
独立脚本里造假条件正是早先 `GT/latent crop or VAE mismatch` 的成因。
**正确做法是在真实训练路径加 `--probe-grad` 模式**，不是另写假数据脚本 —— 待做。
因此**当前 λ 没有实验依据，训练不应启动**。

**(e) A/C/B 收敛对照正在 4090 跑**（`abc_invert.py`：A=L1+LPIPS+latent 正则、
C=A+墨量、B=C+clDice；相同样本/初始化/优化器/**相对收敛判据**；
四类读数：逐字 frag、墨量保留率、latent 漂移与 round-trip 稳定性、
OCR/E-G 另跑）。结果出来前不做任何结论。

新增 [docs/1031/P1_IMPLEMENTATION.md](docs/1031/P1_IMPLEMENTATION.md)。

2026-11-02 08:14（**P0.5 与时间步审计完成；一个符号 bug 作废了 P0.5 首版结论**）：

用户提出三处收紧（frag 是 mean-of-ratios、BCE+Dice 不约束拓扑、需先做 P0.5）
并给出 P0.5 的 A/B 设计。**三处全部属实**，其中第一处我在 P0 文档里确实混淆了。

**(a) 指标陷阱已确认并修掉。** `frag_ratio` 是**逐图比值再平均**：
同一批 K val100 数据，mean-of-ratios = **2.657**（破碎），
ratio-of-means = **0.847**（粘连）——**相反读法，差 1.810**。
实测 K 上 **37/100 过度破碎、24/100 错误粘连、仅 39/100 持平**，
一个平均 frag 同时掩盖两个方向的失败。
已在 `src/eval/metrics.py` 加 `topology_split()`（over/merged/parity/net/frag），
纯新增、`frag_ratio` 数值未变，31 项相关测试通过。

**(b) ⚠️ P0.5 首版结论作废（自我更正）。** 首版报告 B（+soft-clDice）把 worst20
的 frag 从 9.088 打到 **1.076**，据此断言「拓扑项提供了重建项没有的修复梯度」。
**该结论是符号错误造成的假象**：墨是暗的，正确写法是 `sigmoid(+k(0-mean))`，
我写成 `sigmoid(-k*mean)`，导致墨迹概率**整体反相** ——
变体 B 实际在优化「让背景匹配 GT 的笔画掩码」，等于**把字擦掉**，
连通块数自然趋近 1，看起来像完美修复。

**修正后（同一 A/B，同字同预算）：**

| 组 | A（纯重建）| B（+clDice）| B 逐字胜 |
|---|---|---|---|
| worst20 | 9.088 → **2.611** | 9.088 → **2.275** | 13/20 |
| random20 | 1.090 → **1.567** | 1.090 → **1.707** | 10/20（4 持平）|

worst20 逐字 Δfrag(B−A) 均值 **−0.336、标准差 1.494** → **与噪声不可区分**；
随机字上 B 反而更差。**「拓扑项有独立价值」未被证明。**

**(c) 时间步审计（新，`ts_window_audit.py`）。** margin（打碎笔画后损失上升量）
随 t **单调增大**：t=0.05 时 +0.0001 → t=1.0 时 +0.0089（约 90×）。
**旧代码的 `latent_struct_max_t=0.3` 落在信号最弱区间**（+0.0024，仅为 t=1.0 的 27%），
不能照搬。但 margin 绝对量级很小（结构损失本身 O(0.5)），需大权重并监控梯度。
理想估计（err=0）下 margin 恒为 0 是**结构性**的：精确 v 下单步欧拉恰好还原 z_gt，
「哪个 t 有效」只在真实误差下才有定义。

**(d) 净结论：P1 的前提尚未建立。** P0.5 说拓扑项在 inversion 下无额外收益，
时间步审计说它的训练信号偏弱。两者合起来 →
**「加 clDice 就能修断笔」目前缺乏证据**。GARU 仍然不启动。
若继续 P1，先按 P05 文档的「修订建议」把对照做扎实（加大预算、加变体 C 分离墨量项、
逐字报 over/merged 与**墨量保留率**、验收含 OCR/E-G）。

**(e) 一个反复踩的坑：墨迹极性。** `topology_split` 首测、`p05_invert.py`、
`ts_window_audit.py` **三次**都因「暗=墨」写反而静默失效/反相。
两处已加断言（参考掩码非空）。**凡图像转墨概率，先断言掩码非空。**

新增 [docs/1031/P05_TOPOLOGY_LOSS.md](docs/1031/P05_TOPOLOGY_LOSS.md)（含自我更正）、
[docs/1031/TS_WINDOW_AUDIT.md](docs/1031/TS_WINDOW_AUDIT.md)。
**未启动任何训练。**

2026-11-02 07:50（**P0 判定完成：断笔生在 latent，不在 Decoder**，4090 GPU n=100）：
用户提出「瓶颈主要不在 Decoder，下一步转向生成器 latent 与结构监督」。逐条核对后
**核心判断成立**，并补上了它缺的那个决定性实验。

**(a) 代码事实核对（全部属实的部分）：** GAR 目标确无连通性监督——
`src/unet/joint/gar.py:64` DINO 取 `x_norm_clstoken`（全局 CLS，无空间定位）、
`:86` Gram 只用整图 Gram 矩阵的 L1（纹理统计，不保位置），MSE/LPIPS 亦不强调细笔。
训练 latent 确为单步欧拉：`objective.py:118` t∈[0.2,0.5]、
`:133` `zhat=zt-t*v`，与推理的完整 ODE 轨迹（t=1 起）分布不同。

**(b) 一处事实更正：** 报告称 `fragment_share` 是「小于总墨量 0.5% 的连通块占比」——
**不对**。`src/eval/metrics.py:133 frag_ratio` 是**连通块数之比 pred/GT**。
结论不变（Frag 变好不代表笔画接通），但依据的描述要改。

**(c) P0 关键实验（本次新跑，n=100）：**

| 变体 | 墨量 | 连通块 | frag |
|---|---|---|---|
| GT | 0.1943 | 11.99 | 1.000 |
| **GT→VAE→RGB** | 0.1939 | 15.83 | **1.029** |
| K 输出 | 0.1801 | 10.15 | **2.657** |
| K 输出→重编码再解码 | 0.1800 | 9.88 | **2.606** |
| GT/K 中点 latent | 0.1961 | 30.32 | **6.679** |

**Decoder 能干净画真字形（frag 1.029，仅 1/100 字 >1.5；K 是 37/100）。**
把 K 输出重编码再解码 frag 几乎不动（2.657→2.606）→ **破碎是 latent 的稳定属性**。

**(d) 两个新发现，修正了建议里的 P0 第二项：**
- **latent 误差大小与破碎几乎无关**（corr **+0.066**）：小 |Δz| 组 frag 2.16、大组 3.19。
  所以「对 K latent 做 GT-oracle inversion」若只优化重建，**不会显著降 frag**；
  inversion 的目标必须**直接含连通性项**。
- **中点 latent 反而最碎**（frag 6.679）。GT 与 K 处在不同结构解上，
  线性插值落在无意义的中间区。**不能靠往 GT 方向线性拉近解决断笔。**

**(e) 既有 T4 已给同向结论**（`docs/1031/p125_phase2_diag.md` §6，300 张真迹往返，
P3A@20k 口径）：重建 OCR 100%、SSIM 0.974、frag 1.002，预登记判据直接输出
`reconstruction clean -> optimize generator`。本次在 **K** 上独立复现
（K 正是 T4 当时未覆盖的 checkpoint）。

**(f) 另一发现：结构监督基础设施存在但当前训练路径够不着。**
`src/train/latent_structure.py` 已有 `_balanced_bce_dice`（Dice 族连通项，
正是 P1 想要的形式），`src/train/trainer.py:442` 有挂载点，
但 K 走的 `tools/style_matrix/runtime/` 里**没有任何结构 loss 接线**（grep 零命中）。
旧的 `scripts/legacy_py/train.py:518` 另有「flow 模式下硬禁用结构辅助」的保护。
→ P1 需要**新接线**，不能靠改 flag。

详见 [docs/1031/P0_LATENT_ORACLE.md](docs/1031/P0_LATENT_ORACLE.md)。
**未启动任何训练**；GARU 仍未训练（`run_garu.sh` 待命，且按上表其收益存疑）。

2026-11-01 22:34（**GARL 4h 长跑启动 + GARU 解冻臂实现完成**，4090 tmux `garl`）：
按用户 12h 预算「先让 GAR 跑 4h，中间 eval 观测，同时做好解冻实现」。

**(a) GARL 长跑**：spec `assets/d_20261101/specs/GARL.json`（make_gar.py 一并生成）。
与 GAR **同一实验、两个预算**：同起点 K、同冻结、同目标函数，只改 LR horizon 与 ckpt 间隔。
- 4000 步（**11.93 epoch**），`ckpt_every=eval_every=250`（16 个 ckpt × 1.71GB ≈ 27GB，
  磁盘 182G 余量够），实测 0.285 step/s，ETA **≈3.97h**（约 02:35 完成）。
- ⚠️ **GAR 不是 GARL 的前缀**：672 步之后两者 cosine 日程 horizon 不同、LR 路径分叉，
  **不可互相 resume**；但同步数下可比。
- 启动即复现 GAR 第 1 步损失（mse 0.007525 / lpips 0.031836 / DINO 0.490945 /
  gram 0.001214），确认两条线同源。

**(b) GARU 解冻主模型——设计与实现已就位，尚未训练**：
- 起因：D2 **其实已经跑过联训**（`joint.arm=J3`），当时结论「联训伤了 Writer」
  （direction 0.4291）**已作废**——`build_specs.py` 剥掉了 `transfer_style`，
  导致 D1/D2/D3 全是「K 主干 + **随机** style 分支」（33/368 张量不同，
  max|diff|=36.06 在 `style_injections.2.gain`）。所以 **联训至今未被干净测过**。
- `joint.arm=GARU`：同 GAR 目标，改 `freeze_backbone=False` + `skip_fm=False`
  + 保留生成器图（`detach_image=False`）；**显式补回** `transfer_style=True`、
  `calibrate_gains=False`（否则 `condition_report(calibrate=True)` 会把 K 的
  gain 14.81/24.27/37.06 重标成 6.01/19.87/22.52）；`lr_backbone=5e-6` 沿用 D2。
- **验收口径必须换**：不跑 frozen-K 审计（生成器本就该动），改为与 K 的**配对比较**；
  此时 direction 反而是有效读数。
- 两道门已建：① CPU 构造预检 `check_spec_init.py` 实测 GARU
  **368 tensors max|diff|=0.000e+00**（起点确实是 K）+ **trainable 362/365**（确实解冻）
  ——这正是能提前抓住 D2 那个 bug 的检查；② 梯度路由探针 CPU 侧已验证图策略
  （GAR/G2J4 阻断、GARU 保留），GPU 侧数值待 GARL 让出显卡后补跑。
- `tools/d_20261101/run_garu.sh` 会先等 GARL 结束，再依次过两道门并训练 2500 步（≈2.5h）。

2026-11-01 21:19（**GAR 解码器后训练启动并跑完 2 epoch，4090 tmux `gar`**）：
按用户要求「不动 CFG、保持 K 的原貌、复用已有实现」，把既有 GAR 目标接进仓库审计过的
joint 训练链路（**没有**另写训练脚本），只训练解码器。spec
`assets/d_20261101/specs/GAR.json`（由 D1b 派生，生成器 `tools/d_20261101/make_gar.py`）。

- **CFG 保持 1.0**：生成器只在 `condition_dropped=True` + `cfg=1.0` 下调用，与 K 部署口径一致。
- **K 原貌审计通过**：step 100 checkpoint 对 K 逐张量比对 `368/368 tensors, max|diff|=0.000e+00`
  → `delta` 与 `ema` 均 IDENTICAL，解码器 138 张量确实在动（total norm 2434.82）。
- **只改两处**：`joint.arm=G2J4→GAR`（目标函数换成 MSE+LPIPS/DINO+10×Gram，**无 edge 项**）、
  `decoder_lr 5e-6→5e-5`（5e-6 在 1000 步只动 ~1e-3，等于没动；本线只跑 2 epoch，必须真能移动）。
  另 `compile=False`（`skip_fm` 下生成器不编译）。
- **曝光 672 步 = 2 epoch**（21460 unique 作品，`image_batch=64` → 1 epoch = 336 步），
  实测 **0.287 it/s（3.48 s/step）**，全程 ~39 min，peak 19.28 GiB / 24.5 GiB。
- 启用前提先修掉一个真 bug：旧独立脚本 `tools/d_20261101/gar_train.py` 直接把 CSV 的
  `script_id∈{0,3,4}` 喂给只有 4 行（3 字体+null）的 `backbone.script.weight`，越界触发
  `CUDA error: device-side assert triggered`（**不是** cuDNN 故障）。正式口径必须经
  `font_remap.json→{0,1,2}`、`callig_remap_p125.json→0..46`，且 STD 条件 g 用 σ=0.65 软字形、
  latent 用 `shards_all` 缓存（53522/53522）。该独立脚本已废弃。
- 训练损失（GAR 预期特征：纹理/感知降，pixel MSE 平）：step 1→270，DINO 0.494→**0.244**、
  Gram 0.001212→**0.000694**，MSE 0.00752→0.00826 基本持平。
- **验收六门全过**（对照 D1b，其生成器与 K 逐位相同）：SSIM +0.002288、LPIPS −0.002946
  （两者 100→336→672 **单调**改善）、Ink-IoU **+0.000398**（门是跌幅≤0.003）、OCR 77.78→77.78
  持平（n=90）、w50 仅 +0.28%（无变粗漂移）、writer direction 恒 0.5571（生成器未动）。
  改善量级很小（SSIM 相对 +0.38%）——这是解码器后训练的物理上限，latent 由冻结的 K 决定。
- 面板评测 `assets/d_20261101/eval/GAR_s*`（val100，`--use-ckpt-decoder`）；报告
  [GAR_DECODER.md](docs/1031/GAR_DECODER.md)。

2026-11-01 18:50（**D1c 启动：从 K 正确起点的 6h decoder 长训练，4090 tmux `d1c`**）：
按用户要求，从当前最佳权重 **K**（`assets/abc_20261031/execution/runs/A/checkpoints/0043429.pt`）
重新做 **decoder-only 长训练，ETA 6h**。spec `assets/d_20261101/specs/D1c.json`（由 D1b 派生，
生成器 `make_d1c.py`）。
- **与 D1b 完全同源同法**：`transfer_style=True`、`freeze_backbone=True`、`skip_fm=True`、
  `decoder_lr=5e-06`、`lr_backbone/lr_style_inj/lr_style_repr=0`；
  实测 `grad_norm=0.0`（生成器零梯度）、`decoder_grad_norm 0.35–3.39`（只有 decoder 在动）。
- **只改三处**：`max_steps` 2500→**7500**、`lr_decay_steps` 2500→**7500**（原来 2500 步后
  LR 就压到 min_lr，6h 里大半时间等于不学）、`ckpt_every`/`eval_every` 500→**1000**
  （每 ckpt 1.71GB，减半省 12GB 磁盘；磁盘余量 183G）。
- **不是从 D1b 续跑**，而是从 K 重新起跑，符合「正确的起点长训练」。
- 实测步速 **0.33 step/s**（0.329–0.332 @ step 70–90），7500 步 ≈ **6.3h**，
  与 ETA 6h 吻合。peak 18.29 GiB / 24.5 GiB。
- 启动踩到两个坑已修：① 旧入口 `tools.d_20261101.train` 在远端缺 `common.py`，
  正确入口是 `tools.style_matrix.runtime.train`；② 共享 trainer 断言
  `eval_every == ckpt_every`，只改 ckpt_every 会直接拒绝启动。
- 日志 `assets/d_20261101/logs/train_D1c.log`，权重 `assets/d_20261101/execution/runs/D1c/checkpoints/`。
- **D1b 结论不变**：2500 步时生成器 368/368 与 K 逐位相同，E-G 75.94 = K，OCR 77.78。
  D1c 用来回答「decoder 训更久会不会突破」——预期看 SSIM/LPIPS 是否延续 500→2500 的单调改善。

2026-11-01 18:28（**MoYi GT 标签反推成功，E-G×OCR 已入图**）：按用户要求继续攻 MoYi 标签。
**哈希路全灭**：file/RGB/L/反色/8级量化 5 种哈希，对 26,768 张图索引
（eval200_fixed 187 + eval200 187 + combo_unseen 112 + 主索引 9000 + candidate 8282 + noaug 9000）
**0/187 命中** —— MoYi 的 GT 不在本地任何图库。
**改走「GT 自解码 + 形状一一分配」成功**：
① 项目 OCR 直接读 187 张 GT → 184 唯一字、平均置信 0.613；与 eval200_fixed 位置匹配 137/187，
50 个分歧中 38 个置信<0.5（`復/复`、`彌/弥`、`數/数` 等异体误读）。
② 二值化形状跑匈牙利最优分配 → **163/187 落在同一行**，书家覆盖全 10 位（14–26 张，分布合理）。
③ 用解码字自评 GT 得 **100%（187/187）**，证明标签自洽。
据此把 eval200_fixed 的字+书家迁移给 MoYi 187 行，E-G 与 OCR 均可算：
**MoYi 12ch@50k = E-G 75.18 / OCR 55.23**（此前基于错配协议的 77.82/63.37 作废）。
**E-G×OCR 图已放入 MoYi 12ch（按用户决定 4ch 不放入该图）**，同图并补入 L-prior 190k/256k
（std prior only，无字表）。SSIM×LPIPS 图中 MoYi 12ch/4ch 均保留（该图不需标签）。
CSV 现 151 行。

2026-11-01 18:22（**MoYi GT 反推成功一半**）：按用户要求对 MoYi 做 GT 哈希反推。
**哈希路全灭**：file/RGB/L/反色/8级量化 5 种哈希，对 26,768 张图索引（eval200_fixed + eval200 +
combo_unseen + 主索引 9000 + candidate 8282 + noaug 9000）**0/187 命中** —— MoYi 的 GT 不在本地任何图库中。
**但 OCR 路走通**：MoYi 的 GT 是正常渲染（白底黑字、墨占比 7–15%），直接用项目 OCR 解码得到 187 个字、
184 个不同字、平均置信 0.613；与 eval200_fixed 规范顺序位置匹配 137/187，分歧是 `復/复`、`咏/瓏` 繁简异体互读。
用解码字作标签后 **GT 自评 100%（187/187）**，证明标签自洽；**MoYi 12ch 生成图对该标签 = 48.7%（91/187）**。
此前基于错误协议算出的 63.37% 作废。
**SSIM×LPIPS 中 MoYi 已恢复**（该图不需标签，生成图对自带 GT 原生合规）：12ch 0.5788/0.4318、4ch 0.6008/0.3970。
**E-G 轴仍不可用**：解码只能得字、得不了书家，书家标签无法恢复。

2026-11-01 18:15（**SSIM×LPIPS 补齐 + MoYi 剔除**）：新增 SSIM×LPIPS 全代际图（43 面板，全部重算，
非抄旧报告）。**v80@190k 双第一：SSIM 0.6192 / LPIPS 0.3805**；scan 系列 20k→200k 呈明显台阶
（0.5374→0.6187）。SSIM 与 LPIPS 在这批数据上近似单调一致（同一维度），
与 E-G/OCR 的双轴分离形成对照。
**MoYi 两个点已按用户判定从全部图与表中移除**：其自带 GT 与 `eval200_fixed` 不同批
（最近邻仅 111 唯一行、均差 0.096）、原始协议 CSV 已丢失，用协议补 GT 只能证「顺序」不能证「配对」，不可比。
E-G×OCR 图现为 132 点。

2026-11-01 18:05（**全代际 E-G × OCR 完成：132 个身份可证面板**）：历史面板全部补齐并重测。
关键突破：37 个「只有生成图」的面板，其协议就是 `exp-std/csv/eval200_fixed.csv`（187 行图像本地全可读），
**从协议渲染 GT 后核验全部 exact=True**，零传输补齐 27 个。MoYi 12ch 自带 GT 与协议不符
（最近邻仅 111 个唯一行、均差 0.096），改用协议 GT 后确认其生成图属同一协议，成功重测。
**MoYi 4ch @80k 是历史最强：E-G 85.58 / OCR 83.14（全图 OCR 最高）**；MoYi 12ch @50k 仅 77.82 / 63.37。
CFG 扫描呈对抗：1.2→1.6 使 E-G 86.74→89.93（最高）但 OCR 66.28→65.12。
全图无模型同时占据两轴顶点，必须双轴并列。图 `assets/metrics_index/fig_pooled_eg_ocr_final.png`，
表 152 行 `paired_eg_ocr_20261101.csv`，盘点 `docs/1031/HISTORICAL_PANELS.md`。

2026-11-01 17:50（**D1b 完成 + 统一重测收口**）：D1b 已跑满 **2500/2500 步**，末次记录 0.3507 step/s、
grad_norm 0.0、decoder_grad_norm 0.23，checkpoint `assets/d_20261101/execution/runs/D1b/checkpoints/0002500.pt`
（1.7GB，16:55 落盘，训练进程已退出）。`verify_d1b.py` 断言 **368/368 生成器张量与 K 逐位相同**（max|diff|=0），
decoder 138 张量 norm 2434.8 —— 证明只有 decoder 被训练。正式评测（`tools/f_20261101/eval_arm.py`，
val100 100 字）：SSIM 0.5946 / LPIPS 0.3462 / Ink-IoU 0.2886 / 碎片比 2.658，OCR top1 **77.78**（n=90），
pooled E-G **75.94 / EER 30.58**，与 K 的 75.94 完全一致。

统一重测已完成：**107 个身份可证面板**（远端 121 + 本地历史 19 历史点，剔除诊断臂）同时具备
official pooled E-G 与同面板 OCR。口径用旧冻结缓存复现 S4 = 84.908（发布值 84.91）验证。
E-G 特征抽取改在 4090 GPU（D1b 释放后），121 面板数分钟完成；历史 19 面板在本地 4070 上补跑
（`assets/metrics_index/eval_historical_local.py`，复用远端 3461 行参考库）。图与全量表：
`assets/metrics_index/fig_pooled_eg_ocr_final.png`、`paired_eg_ocr_20261101.csv`；
存档盘点 `docs/1031/HISTORICAL_PANELS.md`。旧 45 面板 retrieval/AFC 表已作废，不再引用。

2026-11-01 重测接续核查（**已被 17:50 条目取代**）：D1b 已实读到 2200/2500，0.3502 step/s，生成器 grad_norm=0、decoder_grad_norm=0.618；未增加训练预算。E-G/OCR 统一重测正在 CPU 执行。此前“官方 pooled AUC 实现消失”的判断错误：正式实现仍在 `tools/eval_unpaired/domain/statistics.py`，不可将 retrieval AFC 当成 AUC。OCR 批处理 str/Path 错误已修并重试；面板清单的 step=0 与跨步去重缺陷正在纠正，旧45面板结果不可直接作为最终全局图。

2026-11-01 14:05（**D1b 拉起：修正起点后的 decoder-only，4090 tmux `d1b`**）：复查发现
D1/D2/D3 三臂**从未从 K 出发** —— `build_specs.py` 剥掉了 `transfer_style`，而
`common.py:34-46` 只在 `transfer_style` 为真时才复制 `style_representation` / `style_injections`，
于是三臂都是「K 的主干 + 随机初始化的 style 分支」。三个 injection gain 实测为
59.11/66.84/63.86（K 是 14.81/24.27/37.06），且三臂完全相同（`construct()` 用 `config.seed`
确定性初始化），这就是指纹。**不是 EMA 漂移**：`train.py:198` 冻结时跳过 `update_ema`，
实测 `ema_D1 == raw_D1`（差 0.0）。`check_init.py` 证明：当前 spec 与 K 有 33/368 个张量不同
（max 36.06 @ `style_injections.2.gain`），加 `transfer_style=True` 后 368/368 全等。
该混淆推翻了首轮结论 —— 用 `--decoder-from` 把 D1 的 decoder 挂到 K 上，SSIM +0.0036
（96/100 胜）、LPIPS +0.0047（90/100）、Ink-SSIM +0.0033、Ink-IoU +0.0007、碎片比 +0.2813
五项显著改善，只有容差骨架 F1 −0.0005 显著退化；且 K+D1dec 每项都优于 D3+D1dec，
说明 decoder 从未在 K 上退化。decoder 步数扫描（K 生成器 × D1 的 500/1000/1500/2000/2500）
单调改善且 1500 步已得约 90%，面板 OCR 全程 77.78 不动，骨架 F1 单调缓降 0.0258→0.0253。
**D1b** 从 4090 上已调好的 D1.json 派生（保留 `image_batch 64 / image_micro 8`），
仅改 `transfer_style=True` + 身份，2500 步约 2h。启动即核验：`transfer_style: 34`、
`strict_backbone_equal: True`、`frozen 362 generator tensors`、`grad_norm 0.0`、
`decoder_grad 0.44–3.40`、19.8 GiB / 95% / 416 W。首 checkpoint（500 步）落盘后用
`verify_d1b.py` 断言生成器与 K **逐位相同**。详见 [docs/d_results.md](docs/d_results.md)。

2026-11-01 11:15（**D 计划首轮完成，4090 已空闲**）〔**已被 14:05 条目推翻**：三臂起点错误，结论不成立〕：D1/D2/D3 串行跑完并全部评测，
外加不额外训练的交叉组合 D3+D1dec。实测步速与 ETA 与预估一致：D1 04:30→06:29（2500 步）、
D2 06:29→08:45（3000 步）、D3 08:45→10:44（11000 步）、评测 10:44→10:59。**结论：K 仍最优，
D 计划没有产出可替换它的权重**——配对检验（100 张同图同种子，bootstrap 1e4）里只有退化达到显著：
D1 的 LPIPS −0.0100 与 Ink-IoU −0.0256、D2 的 Ink-IoU −0.0132；D3 全部 n.s.；
D3+D1dec 观感最好（SSIM 0.5965 / LPIPS 0.3428 / OCR top5 98.44 / 碎片比 2.389，均为四臂最优）
但 CI 全部含 0。**机制**：图像域损失奖励平滑高墨量渲染，decoder 靠加粗+合并笔画把碎片比压下去
（端点密度 0.0008→0.0004、连通块 10.16→8.28、笔宽 0.970→1.004 与 GT 齐平），
所以碎片比下降是假改善、粘连加重，Ink-IoU 与 OCR 同步下滑；D1 单独使用时 Writer 身份崩塌
（direction 0.5454→0.1607）。D3 是唯一不伤 Writer 身份的臂（0.5372/0.653）。
**不建议据此追加 2–4h**，增益在 100 字面板上与噪声不可分。另修一处评测缺陷：
`t3_writer_swap` 原先不认 `--decoder-from`，交叉组合的 t3 报告与 D3 md5 完全相同；
direction/amplitude 在 latent 空间算本就不受影响，但 OCR 走图像，原先拿的是 D3 的原样结果，
补跑后为 96.22/98.44。结果表与判据见 [docs/d_results.md](docs/d_results.md)，对照图见
`assets/d_20261101/review/`。

2026-11-01 04:35（**D 计划拉起，4090，tmux `d` 串行 D1→D2→D3**）：按用户裁定停掉 F 计划（F0 未产出 ckpt），改做三类缺陷对应的三个后训练臂，全部从 K（`0043429.pt` EMA）出发、保留完整 Writer 注入、冻结 VAE Encoder、不新增条件网络。实现落 `tools/d_20261101/`（`calibrate.py` / `hard_chars.py` / `build_specs.py` / `tune.py` / `measure.sh` / `show_spec.py` / `run_d.sh`），并改三处运行时：① `runtime/common.py` 的 `optimizer()` 在 style-matrix 分支补上 VAE decoder 参数组（**此前 decoder 静默不训练**，`lr_decoder` 缺省 5e-6）；② `step()` 新增 `fm=False` 路径（跳过速度回归但仍消耗同样 RNG，D1 用）；③ `runtime/train.py` 支持 `freeze_backbone` / `skip_fm` / `decoder_lr`，冻结生成器时跳过 `gradient_report`（否则「style 分支必须有梯度」断言必炸），并把 `steps_per_s` 计时改为带 `torch.cuda.synchronize()` 的 10 步粒度记录（**原先 CUDA 异步导致步速虚高数十倍**）。**实测（nvidia-smi，40 步，单臂独占卡）**：D1 2.83 s/step、峰值 19.8 GiB；D2 2.60 s/step、21.2 GiB；D3 0.64 s/step、22.4 GiB。horizon 由此反推而非预设：D1 2500 步、D2 3000 步、D3 11000 步，各约 2.0–2.2 h。D1 用 **G2J4**（image-only、生成 latent、**detach 生成器**、只训 decoder），D2 用 **J3**（FM + 弱图像 + GT 重建锚），D3 为纯 FM + 困难字过采样（`stage_p2_hard.csv`，1.13×，难度取自**训练集自身**的 `endpoint_density/fragment_share/width_p50/ink_ratio` + 频率，验证集不参与）。坑：`eval_every` 必须等于 `ckpt_every`；卡上残留进程会污染显存测量（曾出现 3 个进程共占 9.8 GiB 导致 D3 假 OOM）。D1 当前 19.8 GiB / 95% / 413 W，ETA ~2.2 h。设计、验收门与判据见 [1101.md](1101.md)。

2026-11-01 01:10（F 计划启动，4090 GPU + tmux 串行）：按诊断结论实现并启动 **12h 单方向后训练**，只做「摘掉有害注入 + 强化 8×8 书家通路」，不碰架构/VAE/主干。实现落 `tools/f_20261101/`（`build_specs.py` / `eval_arm.py` / `pick.py` / `run_f.sh` / README），并改三处运行时：① `runtime/common.py` 新增 `disable_sites/assert_sites_disabled`（gain 是 buffer，`delta*gain` 置零即精确关闭）；② `runtime/train.py` 支持 spec 字段 `disable_injection_sites`，在 raw 与 EMA **各自 load 之后**分别置零+冻结，存盘前强制断言，checkpoint 记录 `disabled_injection_sites`；③ `tools/diag/t3_writer_swap.py` 支持 `--off-sites` / `--gain-scale` / `--cfg`；④ `tools/p125/eval_cpu.py` 支持 `--device cuda`。**冒烟全绿**：60 步→resume 80 步后 `style_injections.0/1.gain` 在 delta 与 ema 中均为 **0.0**、存活 site2 gain 保持 21.6264；四组 LR 比例 5e-6:5e-5:8e-5:5e-5 正确；F1 的 E-G 实测 **eg_samples=4、eg_calibrated=true、achieved ratio 0.0200**（target 0.02，不再像 P3B 静默空转）；`eval_arm` 端到端出 content+OCR+笔宽+writer 四轴（val100: ssim 0.5798 / OCR top1 74.44 / width_p50 7.61）。串行链：s0 K 选择（A@43429 vs P3A@20000）→ s1 四消融 → s2 spec → s3 冒烟 → s4 F0 5k → s5 F1 5k → s6 选优 → s7 赢家 +7k 至 12k → s8 终验+CFG/gain 扫描；tmux `f`，日志 `assets/f_20261101/logs/f_driver.log`，阶段幂等（`state/*.done`）。训练侧前置：abc 链已在 43,429 步 SIGTERM 并落盘完整 `0043429.pt`，GPU 全空。计划与验收门见 [tools/f_20261101/README.md](tools/f_20261101/README.md)。

2026-11-01 00:35（P125 第二阶段机制诊断定稿，4090 GPU）：**四个无训练诊断已在 GPU 上用正确 Top10 数据（`stage_p2.csv`，writer 槽 0–9）重跑完成**。**先更正上一版结论**：10-31 23:45 的 CPU 版取样槽位错误（用了 `p125_trusted_encode.csv` 的通用槽 10–46，而 P1/P2 只训 Top10），该版“书家条件失效”结论**作废**。契约审计（决定性）：stage_p0=10–47（通用）、stage_p1=0–9+47、stage_p2=**0–9 only** 且一对一零混槽；`backbone.writer` 冻结（P0→P3A 漂移 0.0000），真正可训练的 `style_representation.table` **rows 0–9 漂移 0.1862、rows 10–46 仅 0.0017** —— 学到东西的正是 Top10 那 10 行，**训练契约没有错位**。重跑结果：T1（60 行）ΔL_wrong 仅 **+0.0012**、ΔL_null **−0.0289**（空条件更低是单样本 MSE 的必然，不是条件有害）；T2 关掉 32×32/16×16 后 FM loss **下降 0.0154/0.0085**（净负担），关掉 8×8 则书家区分度只剩 **retention 0.334**；T3（900 张，GPU 1.8 min）direction **0.4082**、amplitude **0.5868**、OCR top1 **96.11%** —— 书家条件**确实接通但弱**；site 消融扫描证实书家身份**几乎全由 8×8/576ch 承载**（关掉后 direction 0.3595→**0.1659**），摘除 32×32/16×16 对生成指标无损；T4（300 张）OCR 100%→100%（drop 0.0）、SSIM 0.97405、Ink-IoU 0.97987 ⇒ **VAE 不是瓶颈**。第三阶段单方向定为 **I 注入结构整改**（摘除/门控 32×32+16×16，强化 8×8 书家通路，writer-table 预热 3–5k 后解冻中后段 10–15k），验收门：8×8 retention ≥0.6、direction ≥0.6、amplitude∈[0.8,1.2]、OCR 未见字不退化。训练侧已按用户指令停止：abc 链 A@35k→45k 在 43,429 步 SIGTERM，落盘完整 `0043429.pt`，GPU 已释放，serial 编排已硬停不再重启。报告见 [docs/1031/p125_phase2_diag.md](docs/1031/p125_phase2_diag.md)。

2026-10-31 22:20（P125 S5 链收口，4090）：**P125 全六段完成**（本会话监控期 22:2x 收刀→02:1x P2 完成；02:08 会话失联 20h，期间接管方跑完全链并启动新计划）。heldout 终局轨迹（val100 n=100，同种子行）：P0@50k ssim 0.5573 / P1@5k 0.5636（frag 10.69→2.82，**−74%**） / P2@15k **0.5857**（ink_iou 0.2723，单段最大增量 +0.022） / P3A@20k 0.5857 / P3B@20k **0.5881**（frag 2.64、hole 0.0437 最优）。**EG pilot 门 failed**：P3B spec 的 EG 形态参数未进 resolved_config（仅 pair_fraction 0.3，无 eg/joint 键）→ runtime `eg_skipped=true`（eg_samples 0、decoder_grad_norm 0）静默空转 → probe 无辅助行判 fail；P3B 实为纯 FM 对照（差值 +0.0024 在种子噪声内）。EG 机制待修再验证。4090 GPU 已由**另一会话的 abc_20261031 计划**接管（A@25→35→45k、B@75k、C1@55k、C2@75k，当前 A@35k resume 中），P125 资产只读不再动作。权重登记见 [ckpts.md](ckpts.md)。

2026-10-30 22:05（P125 S5 链，4090）：P0 heldout 全轨迹收齐（val100 n=100，CPU eval 内核，每点 460s 不停训）：1k 0.263 / 5k 0.533 / 10k 0.549 / 20k 0.557 / 30k 0.560 / 40k 0.557（ssim），**自 ~20k 平台化**，训练 fm 同期 −13% 为纯 seen 增益。用户裁定：**P0 收刀于 50k**（编排已挂，50k watcher eval 平台门 ssim≥0.55 通过后自动 SIGTERM→改 plan stop→重 seal→重启链→P1）；裁定**不补 S4@85k**；转入全程目标监控（goal-e8401d41 + 45 分钟巡检）确保 P1→P2→EG pilot 门→P3A/P3B 正确充分完成。计划变更细节见[1030p125.md §2.5.4](1030p125.md)。当前 47.8k 步，1.553 step/s 恒定，peak 20.41GiB。

2026-10-30 13:21（P125 S5 链，4090）：P125 全链拉起（run_p125.sh，tmux p125）：batch512/microbatch512/compile=True，实测稳态 **1.554 step/s**（0.644 s/step），peak **20.41 GiB**（+1.1GiB 容器外常驻）。此前修复空白：`src/unet/io.py` 未传 num_writers（P0 style 分支永久零梯度根因）、microbatch 256→512、P2/P3 source、阶段间 style 权重搬运（transfer_style）、init_p1_table 语法错、build_stage_csvs NameError、新增 seal_ready。SSH 直连 4090（ProxyJump 48 已注释）。

2026-10-29 20:28文档汇总：本次两端SSH重连均被10.222.120.101入口关闭，不能刷新现场进度；未停止/重启训练。最后成功核验仍为19:22的S0 56.7k、S5 56.75k，队列计划不变。全部明文指标及历史实验见[完整报告](docs/1029/full_report/README.md)。

2026-10-29 19:22：S0 56,700/85k、S5 56,750/85k；S4排在S0之后。累计正式速度约1.597/1.660step/s，训练allocated峰值20.02/21.38GiB。S5剩约4.7h；4090的S0剩约4.9h，后接S4约6.4h，共约11.3h，评测另计。55k原子checkpoint及.done均存在。HWD 30面板与跨字核验、CHAED探索回归校准均已完成，CPU执行，未停训练。结果入口[10-29汇总](docs/1029/README.md)。下方是历史快照。

2026-10-29 18:17：新三模型85k对照已启动（4090 S0→S4，48 S5）；旧扩展链保持暂停。最新计划见[focused85k](docs/1029/style_focus_85k/README.md)。以下早前快照保留作历史。

2026-10-29 17:01：S11已完成50k及新指标，双机评测已收口；训练自动队列继续暂停。最新结论见[新评价专题](docs/1029/eval_unpaired/REPORT.md)，下方早期快照保留作历史。

10-29本轮64h队列只读核查：4090 S9到45,650，48 S11到15,050；主控制器及两端later_stage观察器均存活。核心成熟/独立seed链已挂，匹配LR新版等待S9Pair@60k、S11@50k边界激活。H0/H1联合路线未加入自动队列，不能称附件全部候选均已挂齐。

2026-10-29 09:17：4090 S9约44.8k，48 S11约14.15k，训练持续推进。48/64h新版仅暂存：4090等待S9Pair@60k机制评测完成，48等待当前S11@50k机制评测完成，再在GPU空闲边界接续；未停止或修改活动训练。交接登记见各根`later_handoff.json`，实现说明见docs/1028/later_stage.md。

2026-10-29 09:08只读快照：4090 S9到44,150/50k，累计1.239step/s；48已完成J4–J7@5k，decoder_gate选择为空，已自动转入S11冷启动，GPU100%。阶段报告固定使用10-28 21:30截面，新训练状态不回填历史结论；本次文档归档未修改活动源码或训练进程。

后台确认（2026-10-28 23:20）：双机24h队列已运行。4090 S9到500步、GPU100%，后续从同一50k checkpoint依次分叉S9-FM/S9-Pair各到60k；48 J4到1,700步、GPU91%，后续J5→J6→J7各5k。控制器分别为PID887571/3463080，均nohup后台运行。新根为`assets/style_matrix_20261028/generation2full/{4090,48}`；暂停其他实现改动，不再重启当前训练。

最新切换（2026-10-28 22:28）：按[第二代方案](docs/1028/generation2.md)停止旧矩阵延长。48的J0安全停于11,654并完整保存；新J4真实5步通过，J5条件Decoder真实短测及统一评测进行中，通过后自动串行J4–J7各5k。4090的S8约47k，完成50k与评测后接续S9本卡预检及50k冷启动。下方21:30旧队列快照保留作历史，后续安排由本段替代。

更新时间：2026-10-28 21:30（Asia/Shanghai），以下为双机日志与评测快照。完整结果聚合见 [docs/1028](docs/1028/README.md)，计划见 [1027.md](1027.md)，权重见 [ckpts.md](ckpts.md)，资产和空间见 [Data.md](Data.md)、[Disk.md](Disk.md)。

| 机器 | 当前任务 | 步数 / 目标 | 状态 | 速度 | GPU |
|---|---|---|---|---|---|
| 4090 24GB | S8，Local CNN / DynamicConv | 40,400 / 50,000（80.8%） | 正常训练 | 约1.56 step/s | 峰值allocated 20.38 GiB |
| 48GB | J0，5k→12k延长 | 5,150+ / 12,000 | scheduler兼容修复后正常恢复 | 预热后回升中 | 约20.7 GiB，GPU 98% |

速度取正式训练窗口，累计速度仍包含少量启动、保存开销。4090此前S0停在1,350，从1k恢复后已完成50k；当时futex等待的根因未定位，不应称为已明确修复。

## 队列与预计时间

| 机器 | 已完成 | 当前与后续 | 估算 |
|---|---|---|---|
| 4090 | S0/S1/S4/S6各50k并完成评测 | S8（40.4k）→ 等待成对75k选择 | S8训练余约1.7h，另加评测；成对延长另需约9h |
| 48 | S2/S3/S5/S7各50k及评测；J0–J3各5k | J0→J1→J2→J3分别延长至12k | 恢复后按原实测速率估约10h训练+评测，约10-29上午完成 |

4090在五组S完成50k后，脚本等待`selection.json`选一对继续到75k；该阶段不自动挑选模型。48的J延长首次恢复因checkpoint scheduler使用`_last_lr`、代码只读`last_lr`而中止；现已兼容两个键名、校验优化器参数组数量、更新封存源码哈希并从原5k checkpoint恢复。没有跳过身份或配对校验。

## J组Loss进展

J0–J3训练FM末千步日志均值均约0.0402，首千步约0.0525；J2/J3 Image L1从约0.0157下降到0.0106，最后两个千步窗口趋平。图像日志是最后8张microbatch的分量，反向仍累计16张。仅凭训练Loss和唯一的5k固定集评测无法确定收敛步数；继续既定四组12k对照，建议在10k补评。详细窗口与条件见[J组Loss及磁盘审计](ANALYSIS/style_repr_injection_matrix_20261026/j_loss_disk_20261027.md)。

## 已完成的评测

| 模型 | 评测 | SSIM ↑ | LPIPS ↓ | Ink-IoU ↑ | Frag ↓ |
|---|---|---:|---:|---:|---:|
| 4090 S0@50k | 100字，EMA | 0.60275 | 0.33950 | 0.28587 | 2.627 |
| 4090 S1@50k | 100字，EMA | 0.58659 | 0.34940 | 0.28062 | 2.265 |
| 4090 S4@50k | 100字，EMA | 0.59875 | 0.34055 | 0.29513 | 2.299 |
| 48 S2@50k | 100字，EMA | 0.59494 | 0.34554 | 0.28350 | 2.489 |
| 48 S3@50k | 100字，EMA | 0.59756 | 0.34258 | 0.29036 | 2.601 |
| 48 S5@50k | 100字，EMA | 0.59750 | 0.34246 | 0.28509 | 2.385 |
| 4090 S6@50k | 100字，EMA | 0.59796 | 0.34284 | 0.29009 | 2.399 |
| 48 S7@50k | 100字，EMA | 0.59717 | 0.34311 | 0.28572 | 2.477 |
| 48 J0@5k | 187字，EMA | 0.61488 | 0.32198 | 0.34373 | 2.397 |
| 48 J1@5k | 187字，EMA | 0.61494 | 0.32220 | 0.34280 | 2.389 |
| 48 J2@5k | 187字，EMA＋配套Decoder EMA | 0.61977 | 0.31505 | 0.34468 | 2.236 |
| 48 J3@5k | 187字，EMA＋配套Decoder EMA | 0.61934 | 0.31474 | 0.34328 | 2.186 |

J2/J3相较J0/J1有初步SSIM和LPIPS收益，J2与J3差距很小；尚需同协议多seed、实际读图、交叉Decoder和12k评测，无法确认重建锚是否带来稳定收益。S0为不同测试集及训练起点，不能与J组直接排名。

逐样本bootstrap、严重失败率、笔宽/结体/重心、BSD、三阈值2px容差骨架F1、独立Writer及S/J海报已统一聚合到[docs/1028](docs/1028/README.md)。S7补齐后没有超过同表征S3或同注入S6；DynamicConv仍未显示稳定内容/拓扑/书风优势。J2/J3的SSIM/LPIPS增益可靠，但骨架F1不升且彼此不可区分。

## S组当前对照结论

S0是从零训练的`Vector + Global AdaGN`基线，也是目前唯一完成50k正式评测的S模型。S0@50k：SSIM 0.60275、LPIPS 0.33950、Ink-IoU 0.28587、Frag 2.627、SoftInk 1.0249、near-blank 0%。实际海报显示已学会清晰的书法化映射且整体墨量接近GT，但仍有局部粘连、缺/错笔、过粗墨块和结体漂移。

`Skel-IoU=0.0253`是1像素骨架的精确位置IoU，不能直接解释为“拓扑只有2.5%”。阈值0.3–0.7复算均约0.025，排除二值化阈值错误；允许1/2/3像素容差后的对称骨架F1为0.124/0.191/0.256，说明主要问题是精确中心线对位过敏。同一`validation_val100.csv`下，P1@10k/P2@20k/通用预训练FT@25k分别只有0.0156/0.0186/0.0179，S0反而更高。历史Deep-Sym4的0.039–0.045来自另一套187字CSV；0.3–0.9历史值多为显式骨架条件或VAE同图往返，均不可直接比较。当前输出的set标签仍写`eval200fix`但实际CSV是`validation_val100.csv`，属于命名/报告问题。复算证据见[S0骨架指标审计](ANALYSIS/style_repr_injection_matrix_20261026/measurements/verification/s0_skel_metric_audit.json)。

S1仅把注入从Global AdaGN改为空间AdaGN，50k时除Frag外整体低于S0；海报还显示更重的墨量与局部墨块，说明当前Spatial AdaGN并非免费收益。S4（Writer×Local CNN + Spatial AdaGN）恢复到SSIM 0.59875、LPIPS 0.34055，并把Ink-IoU提高到0.29513、Frag降到2.299，是目前新结构中最均衡的一组；但仍未全面超过S0。S7（Multi-Token×DynamicConv）为SSIM 0.59717、LPIPS 0.34311、Ink-IoU 0.28572、Frag 2.477、Writer Top-1 58%，没有超过同表征S3或同注入S6。当前证据支持“局部CNN×Spatial AdaGN”这一交互，而不支持Cross-Attention或DynamicConv本身具有稳定优势。等待S8补齐最后交叉项。

## 路径与运行约定

远端仓库：4090 `/root/Workspace/xy/DiT`；48 `/home/ds/Workspace/DiT`。计划均在`assets/style_matrix_20261027/matrix64/{4090,48}/`，其中`execution/status.json`、`execution/runs/<arm>/train.jsonl`、`checkpoints/`与`evaluations/`为当前事实来源。两机compile、BF16、有效batch512，禁止梯度检查点。

48旧归档、损坏P1残片及普通版QwenImage21基础模型清理后可用磁盘约167G（df快照），串行每任务启动前有25 GiB空闲空间门槛；之后checkpoint和评测仍会增长，需持续核对。4090仓库盘约1.5T可用。禁止自动删除旧checkpoint。48整盘及各工作区归属见[Disk.md](Disk.md)；详细配置、LR restart、数据配对和历史事故见[延长轮记录](ANALYSIS/style_repr_injection_matrix_20261026/extension_round_20261027.md)。

## 48关键结果本地备份

白名单11项已于10-28 12:42全部完成，20,020,117,802 bytes逐项尺寸核验通过并生成`completed.json`。本地G盘剩余约65.2GiB。该备份覆盖metadata、DeepSym4 50k/75k/85k、U100 Base55、J0–J3@5k及Qwen A/C 90k；S组新50k与J组未来12k仍是后续追加项。
## 2026-10-29 15:46 暂停扩展并汇总

按用户要求暂停H0/H1实现与启动；双机controller和later观察器SIGSTOP，当前S11训练、S9评测子任务保留，之后不再自动接下一实验。4090 S9已完成50k：val100 SSIM0.59814/LPIPS0.34543/Ink-IoU0.27672，未超过S0；48 J4–J7各5k高度重合，Decoder晋级为空，S11约44.3k/50k，纯训练剩约1.2h。共享训练面板方向cosine约0.886不是留出风格泛化证据；187字差分n_cells=0。完整数据、实际读图、边界及暂停PID见[10-29汇总](docs/1029/RESULTS_AND_PLAN_REVIEW.md)。旧自动队列ETA暂不适用，恢复前重新定计划。

## 2026-10-29 16:50–17:03 新评价实施与收口

S11完成50k及原协议/新指标；其余S0–S9、J0–J7与P1/P2/Deep75/Deep85/U10055均完成首轮重评。合计24个权重终点、30条原生/统一面板记录，IQA三网、E-G跨字检索/MMD、pooled Clean-FID/KID已收口；E-L仅4090子集有权重。报告见[新评价专题](docs/1029/eval_unpaired/REPORT.md)。不是统一187×3seed或6000图终评，OCR/人工校准仍缺失。

S11 val100：SSIM0.59396、LPIPS0.35151、E-G K64 Macro51.25%；187字Macro48.09%。S5−S0检索+7.75pp，探索性95%CI[+0.50,+15.50]；J4–J7无稳定新增收益。通用IQA校准失败，不据此选审美冠军。

两机评测任务结束。4090旧controller已退出，48旧controller及两端later观察器仍暂停；未启动S9FM/Pair、S10、H0/H1，不自动恢复训练。
## 2026-10-29 书写领域指标首轮

已完成缓存特征上的Style-FID/KID、Writer Verification池化AUC/EER、书家宏平均检索mAP，以及k=5 Density/Coverage；两端complete均存在。按用户要求先交付已算指标，暂停扩展实现。官方HWD、CHAED/TabNet尚无分数，不混入结果表。[已完成指标报告](docs/1029/domain_metrics/REPORT.md)，原始统计在同目录及远端`assets/eval_domain_20261029/`。S5的E-G身份核验点估计最好；S7池化Style-FID更低但身份核验不是最好；J2分布有小幅改善，J4–J7仍接近。未进行新生成器训练、未清理权重，无GB级跨机传输。
## 2026-10-29 18:17 S0/S4/S5等曝光85k续训已启动

新有效根：4090 `assets/style_focus_85k_20261029/4090/`串行S0→S4；48 `assets/style_focus_85k_20261029/48_v3/`运行S5。S0已到50,400、S5到50,200，RNG全恢复，GPU真实更新；短窗口约1.61/1.68step/s。当前起S5约5.8h，4090两组合计约12.5h，另加终点评测/写盘波动。

三组各新增35k更新、17.92M样本曝光；B512/micro512，compile，无梯度检查点；统一200步warmup至3e-5、35k周期终值3e-6。每5k保存，85k原val100+统一187×3seed评测。[计划与核验](docs/1029/style_focus_85k/README.md)。旧generation2/later链不恢复，无S5++或Decoder训练。

## 2026-10-31 A/B/C 后训练实验（4090 串行，进行中）

- 启动：~当晚，serial `assets/abc_20261031/plan.json`（--resident-pid 653463）。
- 实测：A 段 1.46s/step（batch 512, compile）。ETA：A@45k ≈ +10.1h；B@75k ≈ +10.1h；C1+C2 ≈ +10.1h；评测 12 面板 ≈ +2.5h。总计 ≈ 34h。
- 评测点：A 25k/35k/45k（用户口径 80k/90k/100k），B/C2 @75000。协议：187×3 seeds + val100。
- 参照（不重训）：S0@85k 内容参照、S5@85k 风格参照。

## 2026-11-15 96 GPU1：S10-cali-BW VAE decoder 蒸馏（进行中）

按 `VAE.md` 方案在 96 GPU1 跑 `tools/vae/s10_cali_bw`（数据 `data/unified_raw` 393,486 张全量，train/val/test=385294/4096/4096，按 12 书体分层 + 内容 hash 隔离；eval_seen/eval_unseen 已排除）。

- 数据缓存 `experiments/s10_cali_bw/data`：images_u8.bin 25.8G + latents_f16.bin 3.2G（冻结 SD encoder，raw latent 未缩放），编码 ~2304s。
- baseline（原版 SD-VAE decoder，val n=2048）：L1 0.01927 / PSNR 32.86 / SSIM 0.9714 / LPIPS 0.0157 / edge 0.00778 / hf 0.00073。
- P0 完成：384 张分层校准（12 书体×32，墨量分位×笔画宽度），Taylor importance 四流均值 A4.15/B2.85/C4.72/D8.92；剪枝后 **10.657M 参数**（decoder 21.5%）；剪枝初值 cos(A0_gray,pruned)=0.26 属预期（待 P1 恢复）。identity check 修复：cuDNN 对 requires_grad T/F 选不同 conv engine（TF32 舍入差 ~1e-2），已对齐推理 engine 后逐位一致。
- P1 进行中：4000 upd，LR 1e-4 cosine，eff batch 64，实测 ~0.68s/upd ≈ 95 img/s，ETA ~45min；之后 P2 12000 upd（+LPIPS）/ P3 4000 upd（+edge/HF），预计全程数小时。tmux `s10train`，日志 `experiments/s10_cali_bw_run.log`。
- GPU0 `new8train`（8书家×3书体 DiT）不受影响，继续 ~0.99 it/s。

## 2026-11-15 MOSS-Calli-Prune 启动（docs/Moss 方案）

按 `docs/Moss/MOSS_CALLI_IMPLEMENTATION.md` + `Distill.md` 开工，当前阶段=下载+权重处理+代码骨架。

- 资产：`pretrained_models/moss_image_base_minimal/`（96），revision `85975793d8b3d432f1b6e27f352abaa4c2a4c0d3`，10 文件 ~10.4GB（transformer 3 分片+VAE+pipeline 引用+LICENSE），不含 text_encoder/tokenizer。下载 tmux `mossdl` 进行中（~4MB/s）。
- 环境：新 conda env `mosscalli`（torch 2.15.0+cu132 / diffusers 0.39 / transformers 5.23），与 py312 训练环境隔离；ENV_DONE。
- 代码（已同步 96）：`src/moss_calli/` = model.py(NoTextMOSS 4.843B 主干+22.2M 条件，meta 实例化验证 key 齐全)、conditions.py(GlyphEncoder→(64,128,192)@(32,16,8) 金字塔 + StyleInjector I1-token 版零初始化 + ScriptCondition)、weight_loader.py(text_embedder.* DROP_TEXT 白名单审计)、vae_contract.py(pack2/unpack2/BN/encode_moss/decode_moss)、pruning.py(ARCH A0/P1/P2/P3 + slice_state_dict，小模型形状/数值双验证通过)；`tools/moss_calli/` = audit_weights.py(T0 meta 审计)、cache_latents.py(FP16 [128,16,16] mmap+断点)、smoke_forward.py(T1)。
- 本地验证：小尺寸 NoTextMOSS 前向 finite/形状正确；剪枝切片 key 集合与目标 arch 完全一致、抽查张量逐位相等；零初始化条件在 step0 上游梯度为 0 属预期（输出层先学）。
- 待办：下载完成→verify/audit→（GPU 空出后）T1 前向+权重加载→P0 LoRA 训练器→calibrate/prune_export→P1-P4 trainer。

## 2026-11-15 12:22 new8 评测口径修正 + 重训（r3）

- 发现 eval_seen 225 张 img_id 全部 ⊂ train.csv（复现面板非测试）；eval_unseen 是 8 个训练外组合（组合泛化，非主测试）。
- 重新切分：train.csv 16,428→**16,228**（剔除 test200），`eval/eval_test200.csv` 200 张按书家×书体比例分层（seed 20261115，排除 eval_seen），tag=test，为唯一干净测试集。原 train.csv 备份 `train_r1_16428.csv`。
- 协议文档：`assets/new8_20261115/eval/PROTOCOL.md`。
- 旧 run 存档 `runs/S4_scratch_r2`（止于 ~step 10,550，fm~0.19）；**新 run 12:22 UTC 重启**，同 spec/seed，Dataset 16,228 ✓，fm 初值 2.239，ETA ~14h。
- 后续评测点：10k/25k/50k 跑 test200 + seen + unseen 三面板。
