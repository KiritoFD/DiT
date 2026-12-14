# Checkpoint登记

2026-12-07（**美学部署推荐修订：96 binary30k + full100**）：
- 96首选`rescue_96_20261117/S4_binary_0030000.pt`，30000步、1,851,285,257 bytes，原atomic `.done`/SHA登记保持；按夕/來的简洁笔势与回环选为浓墨风格部署候选，不从指标选优。怀素+750/+1000继续完整保留于附录，实际20750/21000，父点binary20k EMA、新optimizer，未改身份。
- `assets/flux-full/runs/S4_top8_flux_full_100k/checkpoints/0100000.pt` + 原默认VAE明确列为部署推荐；100000步，marker SHA `5473c2d582e1856d36ee7ba18b939d447f35214e201527ec9714053c8352c4e0`、1,851,288,137 bytes，EMA推理/全状态恢复分开。持/樂/健/且的笔画层次与字内留白是视觉依据，不仅作为父点。
- [部署报告](docs/handover/DEPLOYMENT_HANDOVER_20261207.pdf)前部7份配置、其余19份附录，具体美学反例与范围同步；正式接受仍`accepted_model=false`，指标负结果不撤回。无权重读取/重hash/拷贝/改动，无GPU、SSH或重评；旧55页报告另存versions。
- 最终56页部署交付报告中，full100与binary30k分别位于第8/9页，第10页为同请求真实美学并排解释；权重身份、恢复路径、A/B用途与QA记录同步，其他checkpoint定位及资产完整保留。

2026-12-07 15:16 +0800（**旧96权重实物恢复登记及4090新评测完成**）：
- 本机现存 `rescue_96_20261117/S4_binary_0030000.pt`（30000，1,851,285,257 bytes，原atomic `.done` step/size一致，既有SHA `65858ef089916439bc2bcd35f2cd34a9d7fabdf5daa92fa05b9c58daa34bbf5a`）；`assets/remote96_eval_20261121/checkpoints/flux_w6_0750.pt`、`flux_w6_1000.pt`（累计20750/21000，各1,851,307,497 bytes，binary20k EMA父点，新optimizer，非30k续训）。后两份没有原native原子marker/全文件SHA，只登记ZIP metadata与size/EMA结构CPU核查，不伪造发布标记。
- 用户明确授权后，三份副本转存 `4090:/root/Workspace/DiT/assets/flux-full/legacy96_eval_20261207/checkpoints/`，总5,553,900,251 bytes；原权重不动。binary20k本机未找到，旧200PNG保留，样图不替代权重。
- 新9组同GT/STD/噪声评测complete；总20唯一生成器+6 VAE组合。三份整体SSIM/LPIPS/Ink/Frag弱于pair110，严格骨架差值区间跨零，放在[报告](docs/handover/DEPLOYMENT_HANDOVER_20261207.pdf)末尾附录，保持`accepted_model=false`。[完整identity/metrics/complete证据](docs/handover/assets/legacy96_same_grade/)保留；本轮包装未额外hash大权重/图片/latent，官方evaluator保留内置协议摘要。

2026-12-07（**部署交付报告与接受边界校正；权重身份/资产未改**）：
- 当前入口：[部署交付 PDF](docs/handover/DEPLOYMENT_HANDOVER_20261207.pdf)、同目录 LaTeX 与 [包索引](docs/handover/README.md)；17 个唯一生成器权重、6 个 VAE9k 组合逐一登记并给出九槽判断、seen/heldout 真实对照。
- pair110@110000（SHA `f3a27082dad814df76f5c2e9f798b7dc3e6f9dc16fc843b3544689198ea00588`）+ VAE9k 为首轮 A/B 候选，原 VAE pair110 为对照/恢复版本；LPIPS 与严格骨架伤害有配对区间支持，不能登记为已接受生产默认，`accepted_model=false`。
- pixel@112500 是有效原子快照、后续训练113890停止、无115k完成；VAE9k发布与末9150日志已核实，10k completion未核实。独立作品/第二训练seed/线上证据未补齐，全部旧checkpoint和负结果保留；本轮没有重hash、拷贝或操作权重。

2026-12-07 03:10 +0800（**最终部署评估登记：推荐 pair110 + VAE9k；pixel partial 与 Qwen-area 仅作场景候选**）：
- 默认部署：`S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt`（SHA256 `f3a27082dad814df76f5c2e9f798b7dc3e6f9dc16fc843b3544689198ea00588`）+ `assets/flux-full/posttrain_1205/decoder_polish_10k/vae_0009000`。最终双面板评测：Train SSIM `0.6640`（第一），heldout SSIM `0.5246`（第二），heldout Ink-IoU `0.3076`（第一），Frag `1.1606`，LPIPS `0.4395`。
- 场景候选：`pixel_sharp_complete@112500`（SHA256 `16bd8763beee8ecc81c70e173b0666a927727b61e4f9e8b254bcca2fcf48e06f`）heldout SSIM/LPIPS 点估计略好，但训练中断、未完整跑完，`accepted_model=false`；`hz_qwen_area_matched_mix50@115000`（SHA256 `20a35348db80e339b8b573676eb21e7c6ae2e7544a3d275ffd3c6d6b031b2237`）+ VAE9k 的 Frag `1.0083` 最接近 1，但 SSIM/LPIPS/Ink-IoU 仍低于默认，仅作完整度优先备选。
- 拒绝：clean57k、PatchGAN、Qwen-topology 系列；FFT 系列无稳定收益。完整证据、逐 checkpoint 方法/效果与视觉页见 `docs/handover/FINAL_CHECKPOINT_EVALUATION_20261207.pdf`。

2026-12-06 13:49 +0800（**4090 `patchgan_lpips_clean57k` 训练与三档 `eval_test200` 登记；保留 `pair110` 为当前推荐开发权重**）：
- `S4_top8_flux_full_posttrain_1206_patchgan_lpips_clean57k`（`4090`，resume `pair110`，`clean_v2_57k`，`ema=0.995`）：
  - `0112500.pt`：eval200 `SSIM 0.5282 / LPIPS 0.4308 / ink_iou 0.2474 / skel 0.01805 / frag 4.555 / soft_ink 0.8181`。
  - `0115000.pt`：SHA256 `6a90bbcbeacfdbe01f306a13beacfb21048e3f3044853b17b403c410a9d76a40`，eval200 `SSIM 0.5303 / LPIPS 0.4298 / ink_iou 0.2445 / skel 0.01773 / frag 4.995 / soft_ink 0.7941`。
  - `0115000.pt + vae_0009000`：eval200 `SSIM 0.5319 / MSE 0.6980 / LPIPS 0.4317 / ink_iou 0.2445 / frag 4.102 / soft_ink 0.7935`。
  - 边界判断：`accepted_model=false`（受 `clean_v2_57k` 中 `restoration_v2` 目标减墨/孔洞点阵分布影响，导致 `Frag` 升高、`SoftInk` 降至 `0.794`；`pair110` 仍保持最优 `Ink-IoU 0.2633 / Frag 1.911`）。

2026-12-06 00:52 +0800（**4090 clean57k 专项后训练 checkpoint 与评测登记**）：
- `S4_top8_flux_full_posttrain_1205_clean57k_hz_cur@112500`：SHA256 `aa1958c6e759065f8dcbd02e0394895db4fd6120f843d6e5fb6fcd1291023fb0`；eval200 `SSIM .529356 / LPIPS .429645 / ink_iou .249177 / skel .017296 / frag 2.676342 / soft_ink .835623`。
- `S4_top8_flux_full_posttrain_1205_clean57k_hz_cur@115000`：SHA256 `479a360804dccd229f479bf7778f57874334e255bb5546223cb4fba9ff83ddac`；eval200 `SSIM .530515 / LPIPS .429450 / ink_iou .245061 / skel .017450 / frag 4.018921 / soft_ink .801330`。
- 两臂均从 pair110 正常续训完成，但评测退化，`accepted_model=false`；pair110 仍是当前整体最优开发 checkpoint。完整分析见 [docs/125/05](docs/125/05_CLEAN57K_RESULTS_20261206.md)。

2026-12-05 18:32 +0800（**4090 `posttrain_1205` Arm 1A `std_envelope` 与 Arm 1B `std_envelope_pair` 终点及评测登记**）：
- `S4_top8_flux_full_posttrain_1205_std_envelope`（`4090`，resume `0100000.pt`）：
  - `0103000.pt` SHA256 `7dfb0d53c32ab1f65f19e22e50adcd46a722415f7ab5b7543b7536f910ec52e8`，eval200 `SSIM 0.5227 / LPIPS 0.4355 / ink_iou 0.2535 / frag 1.8785`。
  - `0110000.pt` SHA256 `1d8d1530dcf2ca454d22aac73915d056f9f74d49d029f0710ed18db89fc05099`，eval200 `SSIM 0.5245 / LPIPS 0.4336 / ink_iou 0.2582 / frag 1.8791`。
- `S4_top8_flux_full_posttrain_1205_std_envelope_pair`（`4090`，resume `0100000.pt`）：
  - `0103000.pt` eval200 `SSIM 0.5278 / LPIPS 0.4321 / ink_iou 0.2601 / frag 2.1333`。
  - `0110000.pt` SHA256 `f3a27082dad814df76f5c2e9f798b7dc3e6f9dc16fc843b3544689198ea00588`，eval200 **`SSIM 0.5308 / LPIPS 0.4305 / ink_iou 0.2633 / frag 1.9113`**（当前最优 post-train checkpoint）。

2026-12-05 01:22 +0800（**4090 接收 100k 父权重校验登记**）：`3090` 的 `assets/flux-full/runs/S4_top8_flux_full_100k/checkpoints/0100000.pt`（1,851,288,137 bytes，SHA256 `5473c2d582e1856d36ee7ba18b939d447f35214e201527ec9714053c8352c4e0`）经用户批准分片上传至 `4090:/root/Workspace/DiT/assets/flux-full/runs/S4_top8_flux_full_100k/checkpoints/0100000.pt`，大小与 SHA-256 均与 `.pt.done` 一致；用作 4090 `posttrain_1205` 四臂 10k 串行队列共同起点。

2026-12-02 12:54 +0800（**3090 support-sampling pilot 两臂完成与评测登记**）：100k 父 checkpoint SHA256 `5473c2d5…c4e0`。control `slotcell_a1_control`@103000 正常完成，checkpoint `assets/flux-full/runs/S4_top8_flux_full_slotcell_a1_control/checkpoints/0103000.pt`，sha256 `775cb219c17e1607ca4f134ff63a689f6de2c00a180e4b4c028949773dd95e5f`；treatment `slotcell_a05_treat`@103000 正常完成，checkpoint `assets/flux-full/runs/S4_top8_flux_full_slotcell_a05_treat/checkpoints/0103000.pt`，sha256 `81b38c8a8006c9f5ac6fa8b1a7b08f02138828ed967add55d8eed80f9d857c17`。两者同面板 eval200 均 n=200，原始结果/评测在 3090 `assets/flux-full/support_ab/`，汇总 `results.json` SHA256 `9df60a56…8633e`。总体 sqrt−control 配对 CI 全跨 0；本 pilot 无证据支持平方根采样优越性。详见 [SUPPORT_SAMPLING_PILOT.md](docs/1201/SUPPORT_SAMPLING_PILOT.md)；不把 pilot checkpoint 标记为新基线或推广模型。

2026-12-01 02:38 +0800（**flux-full 85k checkpoint 与评测已完成，训练继续**）：3090 `assets/flux-full/runs/S4_top8_flux_full_100k/checkpoints/0085000.pt` 的 `.pt.done` 存在；训练日志最新 86,920/100,000，约 0.8055 step/s，训练 PID 64485 存活。CPU EMA eval200fix n=200：SSIM 0.5263324 / LPIPS 0.4309270 / Ink-IoU 0.2517560 / skeleton-IoU 0.0170086 / frag 1.9883317 / soft ink 0.8955984。汇总 `code_rev=unknown`；对 82.5k 为小幅混合变化。只登记状态，未触碰训练或评测。

2026-12-01 01:55 +0800（**flux-full 82.5k checkpoint 与评测已核实**）：3090 `assets/flux-full/runs/S4_top8_flux_full_100k/checkpoints/0082500.pt`（约 1.85 GB，`.pt.done` 存在）。CPU EMA eval200fix n=200：SSIM 0.5267719 / LPIPS 0.4303401 / Ink-IoU 0.2538599 / skeleton-IoU 0.0168293 / frag 2.0323366 / soft ink ratio 0.8965854。训练继续到 84,820/100,000，未中断。

2026-11-30 17:22 +0800（**flux-full 续训到 60k，T3 重启未中断远端**）：
- 最新权重：3090 `assets/flux-full/runs/S4_top8_flux_full_100k/checkpoints/0060000.pt`，1,851,288,137 bytes，已有 `.pt.done`；训练到 60,010，目标 100,000。此次仅检查现有发布标记与文件大小，未额外计算哈希。
- 已评测到 57,500，CPU EMA eval200fix n=200：SSIM 0.5140026 / LPIPS 0.4381235 / ink-IoU 0.2487385 / frag 2.0207955。训练 PID 64485、CPU watcher PID 64896 保持原进程。

2026-11-29 20:12（**pure-clean 50k 终点 + flux-full 启动登记**）：
- **`S4_top8_pure_clean` 0050000.pt**（3090，`assets/top8_pure_clean_20261129/runs/S4_top8_pure_clean/checkpoints/`）：sha256=a2c5e50d5b75e3d4cc6b6db5d11eed55083b0127f040cae2e12eca8c80b3a911，completion.json stopped=false 非中断完成，fm 0.1526@50000。该线终点权重。
- **`S4_top8_flux_full`**（3090，`assets/flux-full/runs/S4_top8_flux_full/`）已启动：scratch，终点 50,000，spec sha 89819ae7…（train.csv）。尚无 ckpt 产出，fm 1.98@step70。与 pure-clean 同配方，仅数据集不同（124,486 全清洗 vs 68,384 全清洗）。

2026-11-29 16:30 +0800（**40k 已评测，最新发布权重 40k**）：`0040000.pt` + `.pt.done` 已在（16:27 核实）；CPU EMA eval200fix n=200：SSIM 0.5165 / LPIPS 0.4403 / ink-IoU 0.2424 / frag 1.7056。35k 权重也已生成。

2026-11-29 12:55 +0800（**pure-clean 训练最新发布权重仍为 30k**）：训练已到 31,960/50,000，30k 权重仍是最新完成发布的 checkpoint（文件/`.pt.done` 已在 12:50 核实）；CPU EMA eval200fix n=200：SSIM 0.5111 / LPIPS 0.4423 / ink-IoU 0.2435 / frag 1.5646。

2026-11-29 12:50 +0800（**pure-clean 最新发布权重 30k**）：
- 3090 `/root/Workspace/DiT/assets/top8_pure_clean_20261129/runs/S4_top8_pure_clean/checkpoints/0030000.pt`，1,851,285,577 bytes；已有 `.pt.done` 的 step=30000、atomic=true。未进行重新哈希或额外加载测试；远端已完成该权重的 CPU EMA eval200fix（n=200）。
- SSIM 0.5111 / LPIPS 0.4423 / ink-IoU 0.2435 / frag 1.5646；运行训练步为 31,730/50,000。该线为 scratch，与 V5@60,672 是不同训练路径，不能只按步数宣称数据清洗的因果收益。
- 本 run 已发布 15 个 checkpoint，总计 27,769,283,655 bytes；本次未下载权重。
2026-11-29 02:12（**3090 pure-clean S4 scratch 训练启动**）：run `S4_top8_pure_clean`（3090，`assets/top8_pure_clean_20261129/runs/S4_top8_pure_clean/`），scratch（无 resume），终点 50,000，边界 ckpt 落盘节奏沿用 S4 规格。尚无 ckpt 产出，启动时 fm 1.617@step150。V5 线 `S4_top8_clean_v5`@60,672 仍为当前最优权重，与本 run 为并行对比关系。

2026-11-29 01:1x（**3090 V5 终点 checkpoint 登记**）：
- **`S4_top8_clean_v5` 0060672.pt**（3090，`assets/top8_clean_v5_train_20261128/runs/S4_top8_clean_v5/checkpoints/`）：sha256=0a81acedd4dce1e8ff53e08fc6b2180022fb8c60bb6f771f52d2e71f66ce1377，`.pt.done` 原子标记；resume 链 = `S4_top8_merged_v4`@40,672（076a024b…197f）+ 20k 清洗数据续训（identity 绑定 V4）。终点 eval200fix ssim 0.5211 / lpips 0.4304。磁盘共 16 个边界 ckpt（每 2.5k 一个），**60,672 为当前该线最优权重**；3090 GPU 已空闲。

2026-11-17 01:45（**96 new8 线 checkpoint 台账更新 + 后训练 fork 登记**）：
- **`S4_binary_scratch`**（binary 数据线，96）：止于 32,564（graceful），磁盘保留 0030000/0032500/
  0032564 及更早边界（根盘 116G 暂不挪）；**0030000.pt sha256=65858ef0…34bbf5a（step 30000，EMA）
  = 后训练四臂共同分叉点**。本地救援副本 `M:/DiT/rescue_96_20261117/S4_binary_0030000.pt`（sha 核验一致）。
- **`S4_scratch`**（原 new8 线，96）：止于 23,440（崩溃），磁盘保留 0020000/0022500，
  0010000–0017500 等 10 个旧 ckpt 已挪 `/dev/shm/DiT_96_ckpts/assets_new8_20261115_runs_S4_scratch/`
  （tmpfs 不可依赖，仅为减压，非备份）。**该线已被 binary 线取代，其 ckpt 不再作为分叉基座。**
- **后训练 fork runs**（96，`assets/new8_20261115/runs/`）：`pt_A`（Klein-GT →40,000，运行中）、
  `pt_A0`（GT 对照 →40,000）、`pt_B`（感知 FM →35,000）；均 resume 0030000 并以
  `continues_identity`=S4_binary_scratch identity 绑定。完成后由队列 P5 统一评测。
- Enhancer（pt_C）非 matrix run：`assets/klein_posttrain_20261117/runs/pt_C/enh_*.pt`（小文件）。

2026-11-15 15:00：**96 双 4090 48G 新 8 书家训练交接文档** → [HANDOVER_20261115_96_new8.md](docs/HANDOVER_20261115_96_new8.md)。
当前 S4 架构从头训正在 tmux `new8train` 运行（step 180/50k，GPU0 ~25GiB），原始全量数据已在 J 盘 `ALL DONE`，96 根盘剩 14G 需定期挪旧 ckpt 到 `/dev/shm`。本页细节以交接文档为准。

2026-11-15 14:58（**96 上 S4 架构从头训已拉起：new8 协议**）：
用户确认「S4 从头训」+「新词表从头定义 8 writer」+ 全部 16,437 张（含额外草书）。
- 数据契约：`assets/new8_20261115/train.csv` 16,428 行（剔除 4 个字体 OOV 字 𢃄/𦗟 共 9 行，
  不伪造字形），8 书家连续 id 0–7、4 书体（楷0/行1/草2/隶3，raw id 0/3/8/11），
  3,885 字、15 个 (书家×书体) slot；`char/callig/font_remap.json` 全在同目录。
  `赵佶`→`宋徽宗` 归一；额外草书 3,320 张 manifest 标 `extra_cursive`。
- 资产：`std_bbox64` 用仓库 canonical `render_base_mask` 重建 7,246 对，草书明确标注
  「以行书 TTF 作内容先验，非草书风格」；`latents/` 5 shards / 16,428 行，
  SD-VAE mode + SF=0.18215 + SHIFT=0，PROVENANCE 与 config 一致，0 读图失败；
  VAE 来自自包含包 `pretrained_models/sd-vae-ft-ema`（96 上加载自检 83,653,863 参数）。
- spec `new8_S4_scratch.json`：`initialization=scratch`、无 source、S4 架构
  (channels 192/384/576, 4 res blocks, repr=2/inj=1)，`num_writers=8/num_scripts=4`，
  batch 512 / micro 256 / lr 6e-5 / warmup 1000 / 50k 步 / seed 90 / compile=False
  （torch 2.13+cu132 先避开编译）；`std_shape_aug=off` 不重建 2.8G bank；`eval_csv=''`。
- 入口修正：`python -m tools.style_matrix.runtime.train`（直接跑文件会相对导入失败）；
  按用户要求 **不设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments`**（脚本里显式 unset）。
- smoke 20 步通过（loss 2.23→2.27、ckpt 1.8G、completion.json rc=0）。
- 正式训练：tmux `new8train`，日志 `logs/new8_S4_scratch.log`，run
  `assets/new8_20261115/runs/S4_scratch`。90 步实测 ~0.91 step/s、GPU0 25GiB/100%，
  GPU1 空闲；ckpt 每 2,500 步约 1.8G，根盘剩 15G，需定期把旧 ckpt 挪到 `/dev/shm`
  或只留最近 2 个（50k 共 20 个 ckpt 会占 36G）。
- 附带：J 盘全量原始数据三批已全部拉完（`clean_full` 6.1G / `mccd_orig` 13G /
  `hcsu_orig` 12G，含合并包与分片，日志 `ALL DONE`）。

2026-11-15 12:45（**新增第二条公网入口：本机 SSH 转发 + Cloudflare quick tunnel**）：
cpolar 通道（`https://323cb187.r6.cpolar.top`）保持原样不动，用户反馈"有点卡"后并行加一条更顺的。
链路：4090 Gradio(:7860) → 本机 `ssh -L 7860:127.0.0.1:7860` → 本机 `cloudflared tunnel --url http://127.0.0.1:7860
→ https://wires-kiss-commissioner-catering.trycloudflare.com`。避开 4090 出网白名单
（4090 连不上 Cloudflare 边缘/`api.gradio.app`，但本机直连正常），且本机 `cloudflared 2026.8.2` 已装。
- 同口径 3 次实测（静态页 `/config`）：cpolar 1.10–1.32s；Cloudflare 0.77–1.01s。
- **真实生成请求**（POST `/gradio_api/call/_on_generate` + 读 SSE 到 `event: complete`，字=用/苏轼/8步/1.6/heun）：
  cpolar 2.17–2.98s；Cloudflare 1.82–2.24s；两条都实际出图，非 HTML 落地页。
- 生成图资源下载：cpolar 1.13–1.44s；Cloudflare 0.80–1.08s。
- 注意：Gradio 6 的 `writer` 参数必须是 int（`"1"` 会被拒：`Value: '1' ... not in the list of choices`）；
  本地 curl 传中文 payload 须用 `--data-binary @C:/...`（Windows 原生 curl 不认 `/m/` 路径）。
- 守护脚本 [tunnel_local.sh](scripts/ops/tunnel_local.sh)：分别看护 SSH 转发与 cloudflared，
  断线各自重连，新 URL 写 `_upload/cloudflared_url.txt`。当前进程已跑、地址未重启（避免换域名）。
- 边界：quick tunnel 无账号，Cloudflare 重启后域名会变；本机必须开机且 SSH 会话存活。
  这是与 cpolar **并行**的备用/更快入口，不是替换。

2026-11-15 12:20（**推理服务默认改为 K + 苏轼；cpolar 转发与推理服务解耦**）：
服务端 `bundlecheck/dist/inference_s5/` 两处默认值改动（已备份原文件 `*.bak_20261115_*`）：
- `ckpts.json`：`default` 由 S5 改为 **K**（`assets/imported_4090/K_0043429.pt`，step 43429，47 writers）。
  `run.py` 读注册表并把 default 置首，UI 启动即加载 K。S4/S5 仍在列表里可切换。
- `tools/gradio_ui/app.py`：书家默认 `value=1`（**苏轼**，标签同步），smoke 默认也走 id=1。
  已核对 `assets/p125_20261030/stage_p2.csv` 的 calligrapher_id→name：0 王羲之、**1 苏轼**、
  2 欧阳询…，且 K/S4/S5 三套映射中 id=1 恒为苏轼，切换 ckpt 后默认值依然有效。
- 验证：`run.py check` 三模型全过；live `/config` 显示 Checkpoint=`assets/K_0043429.pt`、
  书家 value=1；`--smoke` 输出 `writer=1(id=1)` 并出图；公网 `/` 与 `/gradio_api/info` 均 200。
- 转发解耦：新增 `/root/Workspace/xy/DiT/cpolar_tunnel.sh`（独立 tmux `cpolar` 守护，断线自动重连，
  当前地址写 `logs/tunnel_url.txt`）；`serve_inference.sh` 只管理 tmux `infsrv`，不再启停隧道。
  因此**重启推理服务/换 ckpt 不会改变公网地址**；仅 cpolar 自身重连时随机域名会变。
  当前地址 `https://323cb187.r6.cpolar.top`（重启服务后未变，已验证）。
- **书家列表回归修复**：K 有 47 个 writer 槽位，`writer_choices()` 原先按 `range(n_writers)` 展开，
  默认改 K 后 UI 冒出 37 个匿名「书家 10..46」。已改为 `named = min(n_writers, 10)`，
  只保留 0–9 具名书家 + `无条件 (null)`（null 值取该模型真实 `num_writers`，K=47、S4/S5=10）；
  并把 `_switch` 的返回值加上书家选项刷新（`gr.update(choices=..., value=1)`），
  避免 K↔S5 切换后 null 槽位错位。live 实测：K 与 S5 都是 11 项（10 具名 + null），默认仍为苏轼。

2026-11-09 01:55（**推理发行包已落地本地：自包含、只需外部 Python 环境**）：
`M:/DiT/rescue_4090_20261105/inference_s5_selfcontained.tar.gz`（5,721,319,091 bytes / 5.33GiB，
sha256 `64107555…33512d`，解压后 5.80GiB，15,096 个文件）。由 4090 `make_release.py` 生成，
**符号链接全部解引用成实体文件**，在临时目录用包内权重跑 `run.py check` + `run.py smoke` 均 rc=0。
- 内容：`run.py`（serve/smoke/check/list）、`src/`+`tools/` 推理代码闭包、`ckpts.json` 三模型注册表、
  K@43429 / S4@50000 / S5@85000（默认）三份**实体权重** 5.15GiB、VAE `sd-vae-ft-ema` 639MB、
  真实字形库 `std_bbox64` 14999 张 61MB、各模型自己的 writer/char/font remap、
  `requirements.txt`（torch 2.5.1 / diffusers 0.32.2 / gradio 6.31.0 / numpy 2.2.6 / lpips / fonttools / Pillow）、
  `serve.sh`（check/smoke/serve/--no-share）、`MANIFEST.sha256`（逐文件）。
- 用法：`tar xzf … && cd inference_s5_selfcontained && pip install -r requirements.txt && ./serve.sh`。
  无 GPU 时 `DEVICE=cpu ./serve.sh --check` 仅验证资产。
- 剔除项（刻意）：`assets/sweep_models/` 原为同一批权重的第二份软链接拷贝（省 5.2GiB）、
  `__pycache__`、`.gradio` 缓存、`logs`/`rlhf` 运行产物。
- 边界：`src/eval/decoder.py` 的 `VAE_CANDIDATES` 仍有两条 4090 绝对路径，**只是兜底候选**，
  前面的相对路径 `pretrained_models/sd-vae-ft-ema` 已包内命中（verify 证明）。仅支持 U-Net 架构。

2026-11-05 03:00（**本地 G 盘丢失，从 4090 救援下载到 `M:/DiT/rescue_4090_20261105/`**）：
用户报告本机磁盘故障。按[AGENTS.md](AGENTS.md)数据规则例外处理（GB 级传输需明确理由）——此处
理由成立：**G 盘已不存在**（原 48 备份 `G:\DiT-48-artifacts-20261027` 与其 `completed.json` 一并丢失），
其余历史权重无第二条路径。本次只下**推理/起跑必需**的祖先节点，中间 step 不下。
- `ckpt/K_0043429.pt`（1,833,904,557 bytes）← `assets/imported_4090/K/checkpoints/0043429.pt`，
  sha256 `41e1f501…9519e97`。即主线 **K**（= `abc_20261031/A/0043429`，D/C31/GAR 系列共同起点）。
- `ckpt/S0_0085000.pt`（1,827,105,304 bytes）← `assets/style_focus_85k_20261029/4090/runs/S0/checkpoints/0085000.pt`，
  sha256 `34cff94a…9d5fc6be`。S0@85k，val100 SSIM 0.59814 的最强 S 线权重。
- `ckpt/S4_0051024.pt`（step 51024）← `assets/style_focus_85k_20261029/4090/runs/S4/checkpoints/0051024.pt`，
  sha256 `1ce4f782…5de0139`。S4 在 85k 计划下实际只跑到 51024；另核 `matrix64/4090/.../S4/0050000.pt`
  与 `imported_4090/S4/0050000.pt` **同 SHA**（`b4dc1e4f…b904363`），故两者是同一权重、已由 51024 覆盖。
- `small/_rescue_small_20261105/`（**996 文件 / 584MB**，包 sha256 `59883e70…31f8de4b`，传输后 tar 已删）：
  remap/身份表与 `triple_tables_best_minimal`、校准（`calibration_D1/D2`、`char_features`、`hard_chars`）、
  各计划 specs/state/preflight/日志、p125 与 d_20261101 全部评测 JSON+CSV（已剥离 PNG/GT/权重）、
  `metrics_index`、小权重（`style_disc_ce_holdout.pt` 45MB、`writer_brush_critic.pt` 4.2MB 等）。
  **本地 `sha256sum -c MANIFEST.sha256`：996/996 通过。**
- 三个 ckpt 的本地 `sha256sum` 与远端逐一相同，清单在 `rescue_4090_20261105/ckpt.sha256`；总 ≈5.5GB。
- 解包时 `abc_20261031/.../0020000.pt.done` 是远端软链接（指向 P3A），tar 未跟随 → 本地缺该 `.done`。
  它只是 159 字节的标记文件，需要时按 spec 重建，不影响权重。
- **仍只在 4090 上、未下载**：P0@50k、P3A/P3B@20k、P125 分段权重（~1.8GB/个）、
  D1b@2500/GAR@672/GARL@4000（~1.7GB/个）、48 侧 Deep-Sym4 50k/75k/85k 与 J 组（G 盘丢失后已成单副本）。
  如需备份，按上游 ~440KB/s 每个 1.1–1.7h 逐个补。

2026-11-01 22:34（**GARL 4h 长跑进行中；GARU 解冻臂已就位未训练**，4090）：
- **GARL**：`assets/d_20261101/runs/GARL/checkpoints/`，spec `specs/GARL.json`。
  同 GAR 实验的 4h 预算版：起点 K、冻结生成器、GAR 目标，4000 步（11.93 epoch），
  每 250 步落盘（16 × 1.71GB ≈ 27GB），实测 0.285 step/s，ETA ≈3.97h（~02:35）。
  **与 GAR 不可互相 resume**（cosine horizon 不同，LR 路径分叉），但同步数可比。
  审计方式同 GAR：`verify_d1b.py` 必须报 368/368 max|diff|=0。
- **GARU（未训练）**：`assets/d_20261101/specs/GARU.json`，`tools/d_20261101/make_garu.py`。
  `joint.arm=GARU` + `freeze_backbone=False` + `skip_fm=False` + `transfer_style=True` +
  `calibrate_gains=False` + `lr_backbone=5e-6`；2500 步 / ckpt 每 250。
  CPU 预检已过：起点与 K **368/368 逐位相同**、trainable **362/365**（生成器确实解冻）。
  **注意：此臂不适用 frozen-K 审计**（生成器按设计会动），验收改为与 K 的配对比较。
  启动：`bash tools/d_20261101/run_garu.sh`（自动等 GARL 结束）。
  产物将落在 `assets/d_20261101/runs/GARU/`、评测 `eval/GARU_s*`。

2026-11-01 21:19（**GAR 解码器后训练 2 epoch 完成**，4090 `tmux gar`）：
`assets/d_20261101/runs/GAR/checkpoints/`，spec `assets/d_20261101/specs/GAR.json`
（生成器 `tools/d_20261101/make_gar.py`，由 D1b 派生）。起点仍是 **K**
（`assets/abc_20261031/execution/runs/A/checkpoints/0043429.pt`），
`freeze_backbone=True` + `skip_fm=True` + `transfer_style=True` + `calibrate_gains=False`
（继承 K 的 injection 增益，不被 `calibrate=True` 覆写）。
与 D 系列唯一区别：`joint.arm=GAR`（MSE+LPIPS/DINO+10×Gram，**无 edge**）、`decoder_lr=5e-5`。
**审计**：`tools/d_20261101/verify_d1b.py` 对 step 100 实测
`delta`/`ema` 各 **368/368 张量与 K 逐位相同（max|diff|=0.000e+00）**，decoder 138 张量、
total norm 2434.82 → **K 原貌成立，CFG 未动（全程 cfg=1.0）**。
每 100 步落盘 1.71GB，milestones `[100,200,336,400,500,600,672]`（336 = 1 epoch，
672 = 2 epoch over 21460 unique artworks）。实测 0.287 step/s（3.48 s/step），peak 19.28 GiB。
**用途**：检验「解码器侧纹理目标能否在不恶化 E-G/OCR 的前提下抬质量」。
**结果（六门全过）**：@672 SSIM 0.596863 / LPIPS 0.343268 / Ink-IoU 0.288968 / OCR 77.78(n=90)，
相对 D1b 对照 dSSIM +0.002288、dLPIPS −0.002946（100→336→672 单调）、dInkIoU +0.000398、
width_p50 仅 +0.28%、writer direction 恒 0.5571（证明生成器未动）。改善量级小是解码器侧上限。
面板评测 `assets/d_20261101/eval/GAR_s*`（`--use-ckpt-decoder`）。

2026-11-01 18:50（**D1c 起跑：K 起点的 6h decoder 长训练**，4090）：
`assets/d_20261101/execution/runs/D1c/checkpoints/`，spec `assets/d_20261101/specs/D1c.json`。
从 **K**（`assets/abc_20261031/execution/runs/A/checkpoints/0043429.pt`）出发，与 D1b 同法
（`transfer_style=True` / `freeze_backbone=True` / `skip_fm=True` / `decoder_lr=5e-6`），
仅把 `max_steps` 与 `lr_decay_steps` 一起延到 **7500**、`ckpt_every`/`eval_every` 改 1000。
每 1000 步落盘一个 1.71GB ckpt，共 7 个 ≈ 12GB。实测 0.33 step/s，ETA ≈ 6.3h。
落地后同样须用 `tools/d_20261101/verify_d1b.py`（传 D1c 的 ckpt 路径）断言生成器与 K 逐位相同。

2026-11-01 17:50（**D1b 完成并验证**，4090）：`assets/d_20261101/execution/runs/D1b/checkpoints/0002500.pt`
（1.7GB，2026-11-01 16:55 落盘，step=2500，训练进程已退出）。`tools/d_20261101/verify_d1b.py` 实测：
`delta`/`ema` 视角下 **368/368 生成器张量与 K 逐位相同（max|diff|=0.000e+00）**，decoder 138 张量、
总 norm 2434.76 —— 只有 decoder 被训练，生成器完全冻结。正式评测（`assets/d_20261101/eval/D1b_2500/eval.json`）：
SSIM 0.59457 / LPIPS 0.34621 / Ink-IoU 0.28857 / 碎片比 2.6578 / OCR top1 77.78（n=90）/
pooled E-G 75.9375（EER 30.58）。**用途：decoder-only 后训练的干净对照；不得与 D1（错误起点）混为一谈。**

2026-11-01 14:05（D1b 起跑，4090）：`assets/d_20261101/execution/runs/D1b/checkpoints/`，
spec `assets/d_20261101/specs/D1b.json`。与 D1 的唯一区别是 `transfer_style: True` ——
D1 的起点实际是「K 主干 + 随机 style 分支」，D1b 才是真正的「从 K 出发」。
生成器全程冻结，落盘后须用 `tools/d_20261101/verify_d1b.py` 断言与 K 逐位相同。**见 17:50 条目（已完成验证）。**

2026-11-01 11:15（D 计划三臂权重落盘，4090 `/root/Workspace/xy/DiT`）：均从 K
（`assets/abc_20261031/execution/runs/A/checkpoints/0043429.pt` 的 EMA）出发，
路径相对 `assets/d_20261101/`。**三臂均未超越 K，不作为交付权重保留，仅供诊断复现。**

| 臂 | 权重 | 步数 | ssim | lpips | ink_iou | 备注 |
|---|---|---|---|---|---|---|
| D1 | `execution/runs/D1/checkpoints/0002500.pt` | 2,500 | 0.5839 | 0.3562 | 0.2630 | decoder-only；**Writer 身份崩塌**（direction 0.1607） |
| D2 | `execution/runs/D2/checkpoints/0003000.pt` | 3,000 | 0.5932 | 0.3466 | 0.2754 | U-Net+decoder 联合；ink_iou 显著变差 |
| D3 | `execution/runs/D3/checkpoints/0011000.pt` | 11,000 | 0.5927 | 0.3477 | 0.2847 | 纯 FM + 困难字过采样；**不伤 Writer 身份**（0.5372） |

交叉组合 `D3 U-Net × D1 decoder` 不占权重（评测时用 `--decoder-from` 临时拼装），
指标为 ssim 0.5965 / lpips 0.3428 / ink_iou 0.2854 / OCR 96.22，四臂最优但全部不显著。
完整评测在 `eval/{D1_2500,D2_3000,D3_11000,D3_11000_plus_D1dec}/`。

2026-10-31 22:20（P125 链权重收口，4090 `/root/Workspace/xy/DiT`）：全六段边界权重完整落盘（均含 `.done` 原子标记），路径相对 `assets/p125_20261030/`：

| 段 | 权重 | 终评 ssim（heldout val100） | 备注 |
|---|---|---|---|
| P0 | `execution/runs/P0/checkpoints/0050000.pt` | 0.5573 | 收刀边界（原计划 100k，用户裁定 50k） |
| P1 | `execution/runs/P1/checkpoints/0005000.pt` | 0.5636 | writer 表克隆初始化（`p1_init.pt`，seed 125125） |
| P2 | `execution/runs/P2/checkpoints/0015000.pt` | 0.5857 | 50/50 槽均衡 + pair 0.3 |
| P3A | `execution/runs/P3A/checkpoints/0020000.pt` | 0.5857 | 纯 FM 对照 5k |
| P3B | `execution/runs/P3B/checkpoints/0020000.pt` | 0.5881 | EG 臂**空转**（`eg_skipped=true`），实为 FM 变种子对照 |
| 起点桥 | `p1_init.pt`（1,833,904,429 bytes） | — | P0@50k + Top10 表行扰动；sha `ee3475f5…`（源 ckpt） |

EG pilot 门 probe（`execution/runs/P3B_probe/`，0015006.pt）：failed（EG 参数未进 resolved_config，无辅助行）。GPU 现由另一会话 abc_20261031 计划占用，P125 权重只读保留。

2026-10-29 20:28：本次仅归档明文报告；SSH入口关闭，未核验新增checkpoint，不宣称60k或更晚权重已存在。55k完整性沿用19:22已确认记录。

2026-10-29 19:22：新增4090 `assets/style_focus_85k_20261029/4090/runs/S0/checkpoints/0055000.pt`（1,827,105,304 bytes）及48 `assets/style_focus_85k_20261029/48_v3/runs/S5/checkpoints/0055000.pt`（1,847,756,091 bytes），原子.done记录step55000，未复制或覆盖原50k。官方HWD权重在两端各自下载至`~/.cache/torch/hub/checkpoints/VGG16_class_10400.pth.part`，707,488,473 bytes，严格加载10400类完整state成功；扩展名.part不代表未完成。它仅用于冻结评测，非生成模型或新风格教师。CHAED Ridge仅为失败的探索回归器，不进入生成训练。

10-29本轮64h状态核查只读：S9约45.65k、S11约15.05k；未来匹配LR spec尚由边界交接生成，未宣称其权重已存在。未迁移或覆盖checkpoint。

2026-10-29后续阶段修正：新增S10、S0/S4、S11的`*_60_matched`/`*_75_matched`未来身份链，对齐S9现有两段LR。当前24h checkpoint及当前S11冷启动权重保持原身份；检测到另一成熟轨迹已开始时不回滚，交接器登记deferred。

2026-10-29阶段归档：S0–S7@50k及J0–J3@5k的指标副本进入`docs/1028/raw/`，报告未声称其逐run完整代码commit已确定。四个历史实现短SHA已在本地Git对象库解析为完整SHA；checkpoint权重未迁移、未覆盖。新J4–J7@5k已完成，当前48推进S11。

2026-10-28 23:20：新后台队列确认推进；4090 S9从完整403步维护存盘恢复后越过500，48 J4从完整1,675步恢复后越过1,700。后续S9-FM/Pair均由同一个S9@50k本机只读软链接分叉，保留Optimizer/EMA/RNG；J4–J7维持各自Deep85独立起点。未跨机搬运权重。

2026-10-28 22:28：旧J0延长已安全停止，48保存`assets/style_matrix_20261027/matrix64/48/execution/runs/J0/checkpoints/0011654.pt`，SHA `9920864ca489ce98633cf13483d1df4f1b9c13c4ef298a0616400dcb3f7b13ab`。J3@5k与全部历史权重保留。新轮smoke权重仅为链路验证，不作科学训练结果或正式起点；S9随机初始化，J4–J7均独立加载Deep85 EMA和原VAE。

更新时间：2026-10-28 21:30（Asia/Shanghai）。延长轮结果聚合见[docs/1028](docs/1028/README.md)，实时状态见[training.md](training.md)，完整历史索引见[exp.md](exp.md)。

## 路径与检查口径

下文路径均相对对应机器仓库：4090为`/root/Workspace/xy/DiT`，48为`/home/ds/Workspace/DiT`。新计划根目录为`assets/style_matrix_20261027/matrix64/{4090,48}`。

封存口径变更（2026-10-27）：>1MB大资产在ready.json只记path+size不哈希；小文件（spec/代码/remap/CSV头/calibration）保留SHA256并在每次启动及每任务前校验。旧计划`cold50k/4090`、`deep85_decoder/48_v2`的ready为全量哈希口径，均已停止、保留存档。

## 当前实验已保存（2026-10-28 16:30，matrix64计划）

| 机器 | 实验 | 进度与已落盘权重 | 用途 |
|---|---|---|---|
| 4090 | S0 | 已完成50k；1k及每5k checkpoint保留 | 50k EMA已评测100字 |
| 4090 | S1 / S4 | 均完成50k且`.done`、100字EMA评测齐全 | S1空间AdaGN；S4局部表征+空间AdaGN |
| 4090 | S6 | 已完成50k、`.done`及100字EMA评测 | Vector+DynamicConv |
| 4090 | S8 | 训练至40,400+；最新完整checkpoint 40k | Local CNN+DynamicConv进行中 |
| 48 | J0/J1/J2/J3 | 各完成5k并有`.done`与187字EMA评测 | J2/J3评测使用各自checkpoint的Decoder EMA |
| 48 | S2 / S3 | 均完成50k且`.done`、100字EMA评测齐全 | Vector/Multi-Token的Cross-Attention对照 |
| 48 | S5 | 已完成50k、`.done`及100字EMA评测 | 局部表征+Cross-Attention |
| 48 | S7 | 已完成50k、`.done`及100字EMA评测 | Multi-Token+DynamicConv；结果已入docs/1028 |
| 48 | J0延长 | 从5k完整checkpoint恢复，已越过5,150 | scheduler键名兼容修复后继续到12k |

精确路径均相对对应机器仓库：

```text
# 4090
assets/style_matrix_20261027/matrix64/4090/execution/runs/S0/checkpoints/0050000.pt
assets/style_matrix_20261027/matrix64/4090/execution/runs/S1/checkpoints/0050000.pt
assets/style_matrix_20261027/matrix64/4090/execution/runs/S4/checkpoints/0050000.pt
assets/style_matrix_20261027/matrix64/4090/execution/runs/S6/checkpoints/0050000.pt
# 48（将J0替换为J1/J2/J3可得到对应路径）
assets/style_matrix_20261027/matrix64/48/execution/runs/J0/checkpoints/0005000.pt
assets/style_matrix_20261027/matrix64/48/execution/runs/S2/checkpoints/0050000.pt
assets/style_matrix_20261027/matrix64/48/execution/runs/S3/checkpoints/0050000.pt
assets/style_matrix_20261027/matrix64/48/execution/runs/S5/checkpoints/0050000.pt
assets/style_matrix_20261027/matrix64/48/execution/runs/S7/checkpoints/0050000.pt
```

S0@50k评测清单记录checkpoint SHA256 `50d41ee21091f865f3b7315297adeafbba113d934d3094e7203c1e0017a2cccc`；J2@5k为 `30487452a1a790d9e7083dc3e28e1aa7f9242e087f723add516188b2fa11b65c`。本次核查`.done`与评测完成清单，未对GB级文件重新哈希。

外部J2映射内部目标J3；外部J3映射内部目标J4（图像监督+可训练Decoder、无GT重建）。J2/J3的raw/EMA Decoder保存在对应checkpoint中；后续延长必须恢复模型、Optimizer、EMA、RNG并保留身份映射。

2026-10-28 20:50左右，J0延长首次恢复在读取scheduler LR时触发`KeyError: last_lr`。checkpoint本身完整，实际字段为PyTorch标准`_last_lr`。代码改为兼容`_last_lr/last_lr`并校验LR组数，更新ready中该源码SHA后重新启动；模型、Optimizer、EMA、RNG及实验identity仍从原5k checkpoint恢复，没有产生替代checkpoint或绕过完整性校验。

J0@5k的评测随旧计划迁移：`complete.json`内仍保留旧`48_v2`目录的Decoder路径，该旧路径现已失效。配套Decoder文件已位于当前J0评测目录的`paired_vae/c7e005c1…/decoder_ema`，其`identity.json`中的checkpoint SHA与当前J0 `.done`一致；后续使用时按当前checkpoint重新导出或解析现有目录，不要直接打开旧路径。本次未重新哈希Decoder大文件。

## 成熟模型与参考权重

| 机器 | 模型 | 现存步数 | 本轮用途 |
|---|---|---|---|
| 48 | Deep-Sym4 114M | 50k、75k、85k | **J组统一起点85k EMA**；三个checkpoint全部保留（未移动） |
| 48 | U100 Base 72M | 55k | 历史视觉参考（未移动） |
| 48 | Qwen condition A / C | 90k | 历史条件消融（未移动） |
| 4090 | P1 | 10k | 保留；S组从零训练不加载。**2026-10-27归档至`assets/_archive_20261027/u100_p1p2_20261025/p1_runs/`，永不删除** |
| 4090 | P2 | 20k | 保留；J组从Deep85开始不加载。**同上位于`_archive_20261027/u100_p1p2_20261025/p2_runs/`** |

归档明细与清理确认门见[Disk.md](Disk.md)；数据资产与重建配方见[Data.md](Data.md)。

## 48→本地关键权重备份（2026-10-27）

本地目标为`G:\DiT-48-artifacts-20261027`，完整白名单及远端绝对路径见[下载清单](ANALYSIS/remote48_backup_20261027/manifest.json)。Deep-Sym4 50k/75k/85k、U100-Base 55k、J0/J1/J2/J3各5k、Qwen-condition A/C各90k及69MB元数据包已于10-28 12:42全部落盘；总计20,020,117,802 bytes，逐项尺寸核验通过并生成`completed.json`。未纳入可重建数据、cache、逐样本PNG和普通中间权重。S组新50k和J组@12k属于后续追加项。

## 数据资产与配对

- `p2_train.csv`两机SHA一致（`976b573d…`）；`generic48_kxl_top10_20261022/std_bbox64/index.csv`两机SHA一致（`c02cef37…`）——S组协议同源。
- 48的`u100_pretrain_20261024/`此前缺val100.csv、char/font remap（KB级补齐）与std_shape bank。bank按[Data.md](Data.md)配方在48**本地重建**（build_rasters逐位校验+precompute_bank，seed90），**重建结果与4090的bank SHA完全一致**（`bc3db05f…`）——零GB级传输达成同协议。曾尝试的2.8GB跨机中转已中止并登记为反面案例（见[AGENTS.md](AGENTS.md)数据规则）。std_shape_bank.pt为>1MB资产，按新口径只登记path+size。
- J组沿用旧校准文件`deep85_decoder/48_v2/calibration.json`（未改动，路径不变）。

## 排除项（沿用）

旧计划目录曾按[Disk.md](Disk.md)归档。4090的`cold50k/4090`及P1/P2关键归档仍保留；48旧归档已于15:27按用户确认删除，但`deep85_decoder/48_v2/calibration.json`与`train_unaugmented.csv`始终留在原位，当前`matrix64`中的J checkpoint副本也完整保留。48不完整P1传输残片已删除，4090完整P1@10k/P2@20k不受影响。`matrix64`计划的probe日志继续留作吞吐证据。
## 2026-10-29 15:46 暂停扩展并汇总

按用户要求暂停H0/H1实现与启动；双机controller和later观察器SIGSTOP，当前S11训练、S9评测子任务保留，之后不再自动接下一实验。4090 S9已完成50k：val100 SSIM0.59814/LPIPS0.34543/Ink-IoU0.27672，未超过S0；48 J4–J7各5k高度重合，Decoder晋级为空，S11约44.3k/50k，纯训练剩约1.2h。共享训练面板方向cosine约0.886不是留出风格泛化证据；187字差分n_cells=0。完整数据、实际读图、边界及暂停PID见[10-29汇总](docs/1029/RESULTS_AND_PLAN_REVIEW.md)。旧自动队列ETA暂不适用，恢复前重新定计划。

## 2026-10-29 新评价与S11终点

48 `assets/style_matrix_20261028/generation2full/48/runs/S11/checkpoints/0050000.pt`已完整落盘，step=50,000，size=2,044,369,601 bytes。读取既有`.done`的登记SHA256：`47221eccda23b2a1e97469bf7594707933ad8ddefdaea5600d0a84e3acc3e691`，未重新哈希大文件。

24个权重终点的现成PNG已重评；历史P1/P2/Deep75/85/U10055通过逐张GT RGB像素匹配确认语义，保留原protocol.json的EMA、采样和STD身份。[完整报告](docs/1029/eval_unpaired/REPORT.md)。未移动或修改旧权重，无两训练机之间的权重互传。S10无权重，H0/H1未启动。
## 2026-10-29 书写领域指标首轮

已完成缓存特征上的Style-FID/KID、Writer Verification池化AUC/EER、书家宏平均检索mAP，以及k=5 Density/Coverage；两端complete均存在。按用户要求先交付已算指标，暂停扩展实现。官方HWD、CHAED/TabNet尚无分数，不混入结果表。[已完成指标报告](docs/1029/domain_metrics/REPORT.md)，原始统计在同目录及远端`assets/eval_domain_20261029/`。S5的E-G身份核验点估计最好；S7池化Style-FID更低但身份核验不是最好；J2分布有小幅改善，J4–J7仍接近。未进行新生成器训练、未清理权重，无GB级跨机传输。
## 2026-10-29 S0/S4/S5@85k计划

各自本机50k checkpoint通过软链接作为新run起点，完整恢复raw/Optimizer/EMA/RNG；原权重不覆盖、不互传。新权重将写入4090 `assets/style_focus_85k_20261029/4090/runs/{S0,S4}/checkpoints/`及48 `assets/style_focus_85k_20261029/48_v3/runs/S5/checkpoints/`，55k起每5k保存至85k。目前只确认已越过50k，未把未落盘步数当作checkpoint。

48旧`48/`、`48_v2/`为保存/评测interval启动校验失败记录，均无optimizer更新；v3统一eval_every=ckpt_every=5000后已正常推进。[身份与计划](docs/1029/style_focus_85k/README.md)。
2026-12-01 04:16 +0800：3090 `S4_top8_flux_full_100k` 实测 91,680/100,000，最新完整 checkpoint 90k（本次未触碰训练权重）；90k CPU EMA eval200fix n=200：SSIM .5270837 / LPIPS .4298430 / Ink-IoU .2543299 / skeleton-IoU .0167695 / frag 2.1758515 / soft ink .8995662。100k 尚未发布。排队器已换成新脚本，接续 3k matched pilot；试验尚未启动。
2026-12-02 15:09 +0800：3090只读复核100k父run及两条103k pilot的 completion.json、`.pt.done` 与checkpoint文件一致；100k parent SHA256 `5473c2d5…c4e0`，control SHA256 `775cb219…95e5f`，sqrt treatment SHA256 `81b38c8a…57c17`。两个pilot终点均非停止中断，atomic标记存在。GPU当前0%、15 MiB；本次不下载大权重。详见[docs/122近期结果](docs/122/03_RECENT_RESULTS.md)。


2026-12-03 13:37 CST: active foreground-FM control101110/103000; endpoint103k not yet published. Expected intermediate101k publication requires marker verification; no checkpoint completeness inferred from step alone. Parent100k and all prior assets retained.

## 2026-12-03 13:46 CST · control continuation

- Strict paired comparer and fixed poster source are ready locally and synced. Comparison also splits zero-support targets by whether their writer/script slot is present in training; existing panel has8/9 training slots and excludes 王羲之·行.

2026-12-03 14:06 CST: safe interrupt of foreground-FM pilot. Control checkpoint `assets/flux-full/runs/S4_top8_flux_full_posttrain_1203_control/checkpoints/0102516.pt` step102516, stopped=true, atomic marker SHA `5092f59c152ba671188147188a3b66b138f44969820acdce3d8c02dd1e7b2270` (not a success/quality hash computation by this run; read from checkpoint publication marker). Prior 100k,101k,102k checkpoints retained. Treatment arm did not start.

2026-12-03 14:06 CST: assistant-caused interruption checkpoint102516 saved with `stopped=true`; user did not request stop. Preserved as an intermediate recovery point at `assets/flux-full/runs/S4_top8_flux_full_posttrain_1203_control/checkpoints/0102516.pt`. The user explicitly resumed the complete goal at14:31; control later completed103000 and treatment resumed from parent100k. This historical partial checkpoint remains intact.

2026-12-03 14:34CST: user explicitly resumed matched foreground-FM study. Queue84941/control85038 continue the preserved0102516.pt full state to103k; existing101k/102k/102516 remain intact. Actual trainer102590; no103k endpoint claimed before atomic marker +stopped=false.


2026-12-03 14:44CST: foreground-FM control endpoint0103000.pt normal completion (`stopped=false`, atomic,size1,851,289,353bytes; markerSHA `6a6b03418bdf8a315a178c0f3ebc7ffee26a864b14425af5daa4c2298b12302c`). Treatment fromparent100k is nowactive, no treatment endpoint yet. Earlier interruption was assistant-caused, not user-requested; resume preserves all checkpoints.

2026-12-03 15:45CST: foreground-alpha2 endpoint0103000.pt normally published (`stopped=false`), size1,851,289,481bytes; `.pt.done` markerSHA `66618c306ccd5e1dec14321ffeb791a4b12bae52ed28dcbc8cf6b7e3f1b2cfa6`. Evaluation is in progress; no quality claim.

2026-12-03 16:09 CST: matched posttrain complete. Control endpoint0103000.pt and treatment endpoint0103000.pt both `stopped=false`, atomic `.pt.done`, retained; all earlier parent/intermediate checkpoints retained. Treatment publication markerSHA is `66618c306ccd5e1dec14321ffeb791a4b12bae52ed28dcbc8cf6b7e3f1b2cfa6`. No endpoint weights were moved locally.


## 2026-12-03 · alpha=.5 exploratory continuation

- Parent: `assets/flux-full/runs/S4_top8_flux_full_100k/checkpoints/0100000.pt`; full-state resume. Contract: `assets/flux-full/posttrain_1203/foreground_alpha05.json` and config JSON on3090. Run: `assets/flux-full/runs/S4_top8_flux_full_posttrain_1203_foreground_alpha05/`; status/log under `posttrain_1203/status_alpha05.json` and `log_alpha05.log`; endpoint103000.


- Refreshed19:34 CST: alpha05 remains at100690/103000, no new `.pt.done` marker yet; parent and completed prior arm endpoints are unchanged.


- 19:42:51 refresh: alpha05 atomic marker `0101000.pt.done` published (payload size160 bytes); training proceeds toward103000. Preserve this and future checkpoint files.


- 19:52 refresh: alpha05 progressed to101710; only published checkpoint is0101000 marker so far; trainer remains active. 103000 endpoint not yet present.




## 2026-12-03 · alpha=.5 endpoint

- `assets/flux-full/runs/S4_top8_flux_full_posttrain_1203_foreground_alpha05/checkpoints/0103000.pt`; atomic `.pt.done`, size1,851,289,545 bytes, marker SHA `59ed20ca8906bf1f4790e054af6f8001293d2d8dac177f1eb9ed7dca73a93859`; `completion.json` says requested103000, stopped=false. Full-state parent is flux-full100k.
- Evaluation `gpu_eval_103k/complete.json`; paired result `assets/flux-full/posttrain_1203/results_alpha05.json`; final audit `alpha05_final_audit.json`. Do not accept checkpoint based on one reused panel; LPIPS/SSIM guard regressed. Preserve all artifacts.


## 2026-12-03 21:25 CST · endpoint inventory remains stable

Alpha05 endpoint0103000 remains preserved at3090 as documented above. CPU OCR audit ran with GPU0%; no model checkpoint was altered or removed. The α0.5 candidate remains unaccepted; see [dose report](docs/122/08_FOREGROUND_ALPHA05_RESULTS_20261203.md).

## Terminal inventory · 2026-12-03 21:25 CST

Alpha05 endpoint0103000.pt (1,851,289,545 bytes), atomic marker SHA `59ed20ca8906bf1f4790e054af6f8001293d2d8dac177f1eb9ed7dca73a93859`, stopped=false; preserve as nonaccepted experiment. Parent/control/alpha2 endpoints remain archived. No current GPU job.


## 2026-12-03 22:58 CST · endpoint及身份核验

- alpha05 checkpoint `assets/flux-full/runs/S4_top8_flux_full_posttrain_1203_foreground_alpha05/checkpoints/0103000.pt` 保持原位，1,851,289,545 bytes；marker SHA `59ed20ca8906bf1f4790e054af6f8001293d2d8dac177f1eb9ed7dca73a93859`，completion step/requested=103000、stopped=false。实时核验未读取/重哈希权重本体。三份官方GPU eval identity和已封存paired结果一致；候选不接受。
- raw100k parent作为下一诊断只读来源：marker SHA `5473c2d582e1856d36ee7ba18b939d447f35214e201527ec9714053c8352c4e0`、size 1,851,288,137、step100000正常完成。fixed16 spec引用该完整身份；新诊断不写checkpoint。

## 2026-12-06 · Sharp 4-arm partial checkpoint 状态

- `freq_sharp_pair110` 已正常完成 115k，112.5k/115k checkpoint 与 eval200 均保留；115k 相对 pair110 未达整体接受，pair110 仍为当前最优点。
- `pixel_sharp_complete` 在 111,740 因 `ReferenceBank` 缓存 `KeyError: 205277` 中断，仅保留实际已落盘内容；不得把 111,740 记为完成节点。LPIPS 与 from50k 臂未启动。
- 未移动、覆盖或下载大权重；本次仅拉回固定 20 字竖排 Poster 与 provenance JSON。

## 2026-12-07 · 在线推理选择

- 默认：assets/flux-full/runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt（110k，EMA）+ assets/flux-full/posttrain_1205/decoder_polish_10k/vae_0009000。
- 对照：assets/flux-full/runs/S4_top8_flux_full_100k/checkpoints/0100000.pt（100k，EMA）+ 同一 VAE9k。
- 完整度备选：assets/flux-full/runs/S4_top8_flux_full_posttrain_1206_hz_qwen_area_matched_mix50/checkpoints/0115000.pt（115k，EMA）+ 同一 VAE9k。
- 三份权重 .pt.done 均存在且文件大小核对；服务内三次真实汉字生成成功。只在 GPU 驻留当前一份模型；未改权重。

2026-12-07 同日更正：在线服务已改为上述三份权重同时常驻 GPU，不再按切换卸载；默认 pair110+VAE9k。96binary 未加入本次服务。

2026-12-07 STD 补齐后服务重启仍仅加载上列三份原权重，累计 resident 模型张量 1362 MiB，默认 pair110+VAE9k；新 `assets/serving/std_bbox64_8105_v1` 只改变在线字形条件读取路径，权重文件未改。

## 2026-12-12 · Wave2 单主干探测 checkpoint

本实验是判别器诊断模型，不是可部署S4生成器 checkpoint。所有 best权重和完整早停 history 保留在3090 `/root/Workspace/DiT/runs/kg_s4_agile/single_trunk/`，hash清单在 `checkpoint_sha256.json`。

| arm | best checkpoint SHA256 | 最终步数 | best loss | 同图分类 | generator accepted |
|---|---|---:|---:|---:|---|
| M_img | `92156ff554303154c96e76a6b5ebcd07b24ae0710dca092cb3b3deadfc638fc2` | 19,503 | .5147 | .8918 | false |
| M_T | `668d8b3519b09fd4b531114dbff58bf2090549bc4074300197c103b77ae2153a` | 21,276 | .5928 | .7443 | false |
| M_full | `7fc7689e384bf6c3df8ad5b4b512424559893e7ff78437a3b614e36a962ce95f` | 23,049 | .5020 | .8771 | false |

这些4.99M单干分类器仅用于 Wave2 同字同体跨作者配对实验与字符身份探针；没有一份通过独立作者OOD/泄漏准入，不要加载进S4生成服务。

## 2026-12-12 中午，3090 权重用途复核

以 `/root/Workspace/DiT/runs/kg_s4_agile/` 为根。本次严格加载 `critic_structure_v2/best.pt`（1,773 步）和 `single_trunk/{M_img,M_T,M_full}/best.pt`（依次为 10,638、12,411、14,184 步）并复评。上表登记最终步数，SHA 沿用既有清单，未重新哈希。历史 `pair_2afc` 是同图分类，跨图成绩见 [复算记录](docs/experiments/s4_3090_20261212/replay.md)。

`fsoft_structure_v2/latest.pt`（10,906 步）对应生成图探针，`field_fm_structure_v2/{f0,f1}/latest.pt`（各 10,000 步）对应无条件采样。后三份按运行日志、文件和面板记录核对，未重新加载。旧方向场 `fsoft/latest.pt` 不能混用。本次无新增生成器权重。

## 2026-12-12，3090 原扫描 S4 与判别消融

相对 `/root/Workspace/DiT/runs/pred_bias_1212/`，`raw_binary_v2/S4/checkpoints/0000100.pt` 大小 1,851,285,385 字节，已见 `.pt.done`。模型与 EMA 各 365 项通过严格加载和有限性检查，训练与调度器均为 100 步，记录的改标摘要与训练表修订清单一致。训练仍在继续，恢复时取最新完整发布版本。该权重用于检查训练链路，线上服务未替换。[启动证据](docs/pred_bias/evidence/startup.json)

`xing/90_{I,IA,F,FA}/final.pt`、`source/90_{raw,flux}/final.pt`、`mixed/90_mixed/final.pt` 为 512 步的四分类判别器，7 份均严格加载成功。训练行号和批次摘要一致，Flux 单通道与 I 的输出逐值相同。

2026-12-12，3090 旧原图 S4 停于 29,140 步，runs/pred_bias_1212/raw_binary_v2/S4/checkpoints/0029140.pt，1,851,285,321 字节，已核对原子完成标记与大小。clean7 另起 runs/clean7/S4，不继承旧权重。

2026-12-13 00:50 CST，4090 runs/clean7_pair/S4/checkpoints 下 100、500、1000、2000 步的原子完成标记与文件大小一致。正式组从头训练，旧 184 步试跑在 interval_probe 中单独保存。

2026-12-13，4090 clean7_pair 50K 完成，已严格加载 40K、50K EMA 并采样。3090 clean7 已严格加载 40K EMA 采样。文件标记见 docs/pred_bias/clean7/posters/metrics.json。

2026-12-13，3090 runs/clean7/S4/checkpoints/0042928.pt 的原子标记及大小 1,851,285,065 字节匹配。pred50k 为 4090 配对 50K 的 EMA 推理副本，不是该纯 S4 停点。


2026-12-13，3090 笔画修复父点为 `runs/serve_incoming/runs/clean7_pair/S4/checkpoints/0050000.pt`，step 50000，仅含 EMA、配置和架构，不含父优化器。新 R0/R1/R2 从该 EMA 初始化并建立新优化器，输出到 `runs/stroke_repair/{R0,R1,R2}`；尚未完成最终验收。

2026-12-14 03:05 CST，`runs/stroke_repair/R0/checkpoints/0005000.pt` 与 `runs/stroke_repair/R1/checkpoints/0005000.pt` 均已完成（1,851,318,603 / 1,851,318,603 字节，配套 `.pt.done`）。R0 与 R1 仅用于研究对照，均未通过最终 200 字验收；R2 随后于 07:25 完成。

2026-12-14 10:56 CST，`runs/stroke_repair/R2/checkpoints/0005000.pt` 已完成，配套 `.pt.done`；RepairNet `runs/stroke_repair/repair_net/checkpoints/0010000.pt` 已完成，completion 标记 step 10000、1,097,041 参数。R0/R1/R2 及 RepairNet 均为研究检查点，固定 200 字评测仍在运行，尚未择优或作为发布权重。

2026-12-14 19:17 CST，`runs/stroke_repair/N0_double_dropout_invalid/checkpoints/{0000500,0001000,0001500}.pt` 是误用重复 condition-dropout 的无效短训检查点，已归档，仅作审计证据，不用于评测、续训或发布。Corrected N0 从 pred50k EMA 新建AdamW后重跑，step500 checkpoint待保存。


2026-12-14 本地部署权重备份：`deploy_backup/pair110_0110000.pt`，从4090 `assets/flux-full/runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt`复制；1,851,288,892 bytes，SHA256 `f3a27082dad814df76f5c2e9f798b7dc3e6f9dc16fc843b3544689198ea00588`，与原子`.pt.done`一致。标准部署 VAE 依赖保留于 `data/pretrained/pretrained_models/sd-vae-ft-ema/`（safetensors，334,643,276 bytes）。其它本地模型权重已清理。
