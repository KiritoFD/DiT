# 数据资产与重建

2026-12-13（**clean7 对 Font-S4 clean Flux 配对审计完成**）：
- 独立仓库 Font-S4 中按字符串 `img_id` 对账122,044候选：clean7 keep102,508、非草书excluded19,536完整覆盖，额外草书2,442仅在clean7排除表，保持审计范围外；槽位身份错配/未解释样本均为0。clean7 264改字均和before/after链一致，但Font-S4仍保留原字且全部label_state=probable，train_eligible=0。
- 4090 CPU 96进程对全量Flux图计算墨量、碎点/连通域、bbox、细笔腐蚀proxy、阈值稳定性及keep配对bbox归一形态差；122,044行耗时168.59秒、723.92图/秒。按槽×状态每组最多32例（合计769）调用几何target extractor，均通过输入门，不代表全量或质量通过。GPU未用，图像/标签/train清单未改，未新增图片hash。
- 视觉检查全部状态图板及264条更正配对；clean7 review/reject总体偏低墨、3x3细笔损失偏高，但keep/review/reject均分布重叠，拒绝状态不能直接作为Flux坏样本标签。生成2,000条排除样本人工优先队列、1,000条clean7 keep形态离群队列，均只供人工复核，未改审核决定。
- 后续从3090只读传输了完整`quality.csv` 124,486行，文件SHA256核对一致；按img_id与楷行候选交叉，quality状态与clean7最终keep/review/reject逐行一致，HOLD一行旧quality状态为keep。304行历史quality_character与当前Font-S4 source_label不同：257行有clean7改字记录，另47行属于review/reject且无对应correction行；Fix7的7项是clean7发布版本晚于quality快照造成，保留before/after时间链。差异清单仅给人工复核，不回写标签。

2026-12-07（**旧96同等级评测面板与报告证据登记**）：
- 新评测严格复用 `final_random_eval_20261206` 三个冻结panel CSV、逐行噪声和full-clean GT/STD/remap；三份旧模型各400/308/92输出，新增9组。旧binary实际15槽、共同full-clean为9槽，面板名不替代逐模型训练支持；旧二值GT/seed90+img_id历史图单独存档，不与新表混算。
- 小证据包[legacy96_same_grade](docs/handover/assets/legacy96_same_grade/)含60组汇总、57组配对差值、26配置manifest及新增9组complete/request/config/CSV；固定21张新GT与原报告GT逐像素一致，63张新增模型样例配对核验。报告全量442组GT/模型对照、11例历史六列对照保留来源登记；图像仅显示缩放，未裁剪/配准/修笔。
- 本轮未传输训练图像/latent、未重建或修改训练集。包装/拼图不额外hash图片/latent/大权重；官方评测器沿用内置protocol摘要。极性sidecar及Klein源链边界维持，不自动改/删数据。

2026-12-05 21:40 +0800（**3090 书法数据 v2 深度清洗完成并独立验收**）：
- 全量 124,486 行已完成 G1a 视觉 embedding、G2a VGG16 LPIPS、G2b S4@100k FM/writer-affinity、Qwen3-VL pair/trio 与分组 surrogate 审计；产物在 3090 `data_audit/deep_clean_v2/`。
- 最终 Gold 1,199、Silver 47,374、Clean 48,573；Bronze 75,912、Reject 1。Clean 覆盖 9,223 个字格、3,402 个单例格。
- `manifests_v2/`、`cleaned_images_v2/`、`stroke_bank/`（13,983 patches）、`defect_bank/`（16,431 行）、`latents/v2/`（12 shards）已生成；48,573 行图像身份与 latent 覆盖检查通过，64 行 GPU 重编码/解码验证通过。
- 11,214 行旧 flux 样本因作品 ID 缺失继续隔离；737 行 eval200 近似候选 holdout；29,792 行近重复仅登记、不自动排除。现役 `assets/flux-full/`、v1 图像与 latent 未覆盖。细节见 [docs/data/09](docs/data/09_V2_FINAL_DELIVERY.md)。

2026-12-05 01:30 +0800（**4090 原地重建 `flux-full` 124,486 行 `latents` 完成；`0100000.pt` 迁移校验通过**）：
- 复用 4090 本机已有的 `DiT_clean_v5_20261128/output/train256`（124,486 PNG，约 6.1 GB，软链至 `4090:/root/Workspace/DiT/assets/flux-full/train256`）与 `xy/DiT/pretrained_models/sd-vae-ft-ema`（软链至 `pretrained_models/sd-vae-ft-ema`），未跨机传 PNG。
- 仅传输源码包（7.06 MB）、元数据与 STD/评测小包（53 MB，含 `train.csv`、`train_weighted_50k.csv`、`std_bbox64`、`new8` remaps、`eval_test200.csv` 及 200 张评测图），并经用户明确授权分 18 片上传 `0100000.pt`（1,851,288,137 bytes，SHA-256 `5473c2d5…c4e0` 与 `.pt.done` 逐位一致）。
- 在 4090 上用 `tools/flux_full_v7/cache.py` 原地重建全部 13 个 `latents/shard_*.npz`（`rows=encoded=124486`，`SF=0.17382337054525954`，`SHIFT=1.227033472576295`，耗时 `744.1s`），`cache_complete.json` 校验通过。

2026-12-04（**Top8 full-clean 质量计数边界与复查路线**）：已有台账称124,486张Klein输出的自动空白检查为0、ink ratio>0.45为56张（0.045%）高墨量候选；该56不是人工确认坏图数。当前本地checkout缺完整full-clean逐行审计表和输出生成journal，不能给出“剩余差图总数”。输入包的像素hash transfer验证不等价于输出质量审计。OCR144/来源28审查存在富集/缺失来源偏差，不能外推全量错误率。数据保持不变；先复查56行并恢复逐图source→output provenance、做分层盲审，确认后才另建版本化manifest/latent，细节见[docs/122数据质量章](docs/122/09_DATA_QUALITY_AND_CLEANING_20261204.md)。

2026-12-01 01:55 +0800（**4090 native512 中间结果已清理，256 数据完整保留**）：原始 512px 输出目录已删除；J 盘完整 256px 归档和 3090 `assets/flux-full/train256/` 的 124,486 张 PNG 已核实。3090 训练集/latent 没有改动。

2026-11-30 17:22 +0800（**flux-full 续训清单核实**）：
- 远端在训配置仍指向 `assets/flux-full/train_weighted_50k.csv`，复用原图像与 latent。九槽目标比例：怀素/草11%、欧阳询/楷16%、王羲之/楷20%、王羲之/行10%、米芾/行7%、苏轼/行7%、宋徽宗/楷11%、颜真卿/楷12%、黄庭坚/行6%。
- T3 重启后未重新准备数据、传输文件或修改采样权重；仅从远端配置与运行日志确认原任务继续运行。

2026-11-29 20:12（**flux-full 数据集台账**）：
- 3090 `assets/flux-full/train256/`：124,486 张 Klein 清洗图（train/<书家>/<书体>/<字>/(new_|flux_)<img_id>.png），来源 4090 `DiT_clean_v5_20261128` 全量清洗输出，tar 传输逐级 sha256 校验一致（c2a5860e…f46）。
- `assets/flux-full/train.csv`：124,486 行，sha256 89819ae7ae51bbd80d57e5403a8986d5fab4d3f04393a620d08e6657e0a1ccbe，源 csv = `assets/top8_clean_v5_final2_20261128/train.csv`（sha 26a4e4f0…f4），image_path 全部指向 flux-full 清洗图，sample_weight 统一 1/124486，processing=klein_clean_full_20261129。
- `assets/flux-full/latents/`：13 shards 覆盖全部 124,486 行，cache_complete.json 记录 scaling/shift 与逐 shard sha。audit.json：无空白图，heavy(ink>0.45) 56 张。
- 4090 端 native512 输出（删除前约 23 GiB）未归档；按用户“只要 256”要求已于 2026-12-01 从 4090 工作区删除。J 盘 `DiT_archive_4090_20261129/train256_full.tar` 为完整 256px 存档，3090 上仍有对应全量训练图片及 latent。

2026-11-29 12:55 +0800（**4090 清洗继续推进**）：87,096/124,486 已落盘，status 与 journal 行数一致，约余 37,390；当前输出目录 native512≈17 GiB、train256≈4.4 GiB。卷余 153 GiB，预计剩余输出增长约 9.2 GiB。任务仍在跑，DONE 标记未生成；新增数据未同步进 3090 的在训数据。

2026-11-29 12:50 +0800（**pure-clean 资产与清洗进度**）：
- 3090 当前训练沿用 `assets/top8_pure_clean_20261129/train.csv`（此前构建 68,384 行：57,170 Klein 清洗 + 11,214 原 top8 flux）；本次未变更清单、latent 或标签映射。
- 4090 `/root/Workspace/DiT_clean_v5_20261128/output/` 的 `completed.jsonl` 实读 86,648 行，status 同数 / 总计 124,486，最新记录包含 native512 与 train256 输出路径；全量 DONE 尚不存在。新完成部分仍留在 4090，未并入当前训练。
- 本次只读日志/元数据，未遍历图片、重编码、哈希图片或进行跨机大文件传输。
2026-11-17 01:50（**Klein 后训练数据资产登记，96 `assets/klein_posttrain_20261117/`**）：
- `manifest.csv`（16,228 行 = train_binary.csv 全量，img_id 与 train.csv 完全一致）：
  每行 `gt_path`(=data_binary 二值图)、`klein_path`、二值 ink-IoU、双方墨量、`qualified`
  （τ=0.70 → **合格 14,875 / 回退 1,353**，IoU p50=0.909）；`manifest_report.json` 直方图 +
  `fallback_preview.png` 抽查板。**重建配方**：`python -m tools.klein_posttrain.p0_prepare --plan …/plan.json`。
- `latents_klein_a/`（16,228 行 / 4 shards，**binary 契约 SF=0.17382337054525954 SHIFT=1.227…**，
  与 `latents_binary`/S4_binary_scratch 坐标系一致；PROVENANCE 内含 klein/gt 行数与来源）：
  合格行 = `assets/klein_quality256_capacity/latents_s4`（昨日编码，复用无需重编），回退行 = latents_binary。
  解码 round-trip SSIM klein=0.9816 / gt=0.9831。供 pt_A 的 `latent_shards_dir`。
- `specs/pt_{A,A0,B}.json`+smoke、`plan.json`（origin=30000）、`enhancer.json`。
- VAE：`pretrained_models/sd-vae-ft-ema` 已持久化到 96 仓库根（原 binary spec 指向 /dev/shm，
  fork spec 已改写为仓库根相对路径；副本源 = /dev/shm 自包含包解出目录）。
- 旧目录 `assets/klein_posttrain_20261116/`（scratch@22500 基座产物，含 0.18215 坐标的
  latents_klein_v2/klein_a）**作废保留**，勿用于 binary 基座实验。

2026-11-15 17:35（**全量清洗集已传到 96，供 GPU1 VAE decoder 蒸馏**）：
4090 `/root/Workspace/xy/UNIFIED_RAW/` → 96 `/root/Workspace/xy/DiT/data/unified_raw/`，
tar 流直传（约 10MB/s，~7 分钟），**393,486 张 256×256 灰度 PNG 共 6.9G + `meta/` 全量**
（`train_clean.csv` 393,486 行 + callig/script/char 三张 id map + callig_script_map）。
96 侧实测：文件数一致、随机 5 张 PNG verify 通过、meta 行数一致。来源与清洗口径同上条
（2026-10-05 清洗版，412,169→393,486）。96 根盘余 ~111G，暂不挪 `/dev/shm`。
注意：96 上 `data/selection_8writers/meta/train_clean.csv` 是同一文件的子集副本，
蒸馏若要全量 40 万行请用 `data/unified_raw/meta/train_clean.csv`。

2026-11-15 15:00：**96 双 4090 48G 新 8 书家训练交接文档** → [HANDOVER_20261115_96_new8.md](docs/HANDOVER_20261115_96_new8.md)。
当前 S4 架构从头训正在 tmux `new8train` 运行（step 180/50k，GPU0 ~25GiB），原始全量数据已在 J 盘 `ALL DONE`，96 根盘剩 14G 需定期挪旧 ckpt 到 `/dev/shm`。本页细节以交接文档为准。

2026-11-15 13:25（**8 书家×书体筛选包已从 4090 拉到 J 盘**）：
先核对清洗状态：4090 `/root/Workspace/xy/UNIFIED_RAW/` 是 2026-10-05 的清洗版
（412,169 张原始 → 393,486 张 256×256 干净 PNG、6.9G；`meta/train_clean.csv` 393,486 行，
含 `calligrapher/script/character/source/slot_name`，脚本 `unify_and_clean_raw_dataset.py` 在包内）。
清洗规则：墨量 0.005–0.95、最大笔宽≤60px、CJK 字符校验、256×256 灰度归一；18,683 张被拒。
- 按用户表筛选（严格配对 + **额外把 8 位书家的全部草书也纳入**，因"主要是草书有需求"）：
  颜真卿/王羲之/欧阳询/宋徽宗(赵佶)/楷；苏轼/黄庭坚/米芾/行；黄庭坚/怀素/草。
  `赵佶`→`宋徽宗` 按仓库既有别名归一（`tools/analysis/aggregate_other_calligraphers.py`）。
- **结果**：16,437 张、原始 316,115,725 bytes（0.29 GiB），tar.gz **322,872,278 bytes（308 MiB）**，
  sha256 `771cfbad…3e5b136`；分 4 片（3×100MiB + 8.0MiB），每片 sha256 全 OK。
  来源：mccd 11,602 / hcsu_wild 4,028 / hcsu_bei 449 / hcsu_tie 358，0 缺失。
- 落地 `J:/DiT_raw_selection_20261115/`：4 分片 + `PARTS.sha256` + 合并后的完整 tar.gz +
  `extracted/`（16,437 PNG + `meta/` 全量映射与 393,486 行清洗表 + `selection/manifest.csv`
  逐图标注 strict/extra_cursive + `summary.json` + 清洗脚本/报告）。合并后 sha256 与远端一致。
- 严格配对计数：颜真卿楷 1847 / 王羲之楷 812 / 欧阳询楷 1468 / 宋徽宗楷 769 /
  苏轼行 2176 / 黄庭坚行 1339 / 黄庭坚草 632 / 怀素草 1948 / 米芾行 2126 = 13,117；
  额外草书 3,320（王羲之 1093、宋徽宗 1151、米芾 575、欧阳询 454、苏轼 26、颜真卿 21）。
- 口径边界：这是**清洗后的 256×256 PNG**，不是原始未裁切大图；用户后续"重筛选"若需原图，
  需另从 HCSU `wild.zip`/`bei.zip`/`tie.zip` 与 MCCD 原 ZIP 按 `img_id` 回溯，尚未传。
  4090→本机实测约 50MB/s（42MB shard 0.84s），本次 308MiB 传输秒级完成。

2026-10-29 20:28：本地冻结JSON/CSV展开为docs/1029/full_report明文总报告与早期run/曲线附录；不重采样、不迁移数据，未改变任何数据划分。来源台账随sources.json保留；训练现场快照与外推分开标注。

2026-10-29 19:22：完成两端本地PNG的HWD 30面板评测，输入PNG/CSV身份和特征留于`assets/eval_hwd_20261029/<machine>/`。只下载KB级结果JSON到本地文档，未跨机搬运图像、latent或模型。官方CHAED ZIP在4090 `/root/Workspace/xy/eval_sources/CHAED/`；标注1000条但仅990张/99字，缺GB3632全部10张，覆盖逐项记录于`docs/1029/chaed/coverage.json`，不重映射标签。新回归结果属于明确可用子集，不是完整论文复现。领域指标原始JSON无损压缩为.json.gz，符合文档规模约定。

10-29本轮64h队列核查未新增数据传输或重建；后续仍复用已登记资产及17,408-byte暂存代码包。

2026-10-29后续暂存：两机只上传17,408-byte的later_v1源码包及标准库观察器，包SHA在docs/1028/later_stage.md登记。未传输数据或权重；仅在任务完成边界生成新未来spec并重新封存，当前ready/spec文件保持不变。

2026-10-29阶段归档：将本地现有12个S/J臂的result/geometry/writer JSON及逐样本batch CSV按字节复制到`docs/1028/raw/`；SHA纳入manifest，未重采样、未重跑GPU评测。250行报告、指标和两张海报打包到本地exports；大图仅登记path+size。

2026-10-28 23:20：完整后台队列使用`generation2full/{4090,48}`的封存清单与协议，复用两机已有数据、STD bank和VAE；S侧187字编号转换与STD覆盖已核验。该次启动仅同步源码及小型协议，未传输训练数据或checkpoint。

2026-10-28第二代实验复用两机原有S/J数据、STD bank、VAE与Deep85，未跨机传输权重或数据。仅上传约0.1MB源码暂存包；4090在S8终评后才部署。新计划根为`assets/style_matrix_20261028/generation2/{4090,48}`，source/spec/小文件SHA重新封存，大数据沿用本机资产。

2026-10-27 15:45复核：两机仍在使用matrix64既有S/J数据配置。48清理删除旧归档、损坏P1残片及其他工作区的普通版QwenImage21基础模型，没有删除当前`ready.json`引用、训练数据、原始VAE、GT/STD或`deep85_decoder/48_v2/{calibration.json,train_unaugmented.csv}`；没有进行GB级跨机传输。下方配方与身份约束继续适用，磁盘证据见[Disk.md](Disk.md)。

更新：2026-10-27。原则见[AGENTS.md](AGENTS.md)：**数据缺了先搜索本机、再本地重建；跨机传输几乎不考虑**（本文件登记每个资产的重建配方与配对校验）。

## 机器与仓库

| 机器 | SSH别名 | 仓库路径 | Python |
|---|---|---|---|
| 4090 24GB | `4090` | `/root/Workspace/xy/DiT` | `/opt/conda/envs/cu121/bin/python` |
| 48GB | `48` | `/home/ds/Workspace/DiT` | `/home/ds/miniconda3/envs/vcp-embryo/bin/python` |

## S组协议资产（Top10，两机一致）

| 资产 | 路径（相对仓库） | 校验 | 缺失时 |
|---|---|---|---|
| 训练CSV（23,485行，canonical 0–9） | `assets/u100_p1p2_20261025/p2_train.csv` | 两机SHA一致 `976b573d…` | 重建：从原始标注CSV按Top10筛选（见u100_pretrain记录） |
| latent shards（26片） | `assets/generic48_kxl_top10_20261022/latents` | 每机封存时记path+size | 重建：VAE编码管线，见`PROVENANCE.json` |
| STD store（15,000键 64px） | `assets/generic48_kxl_top10_20261022/std_bbox64` | `index.csv`两机SHA一致 `c02cef37…` | 重建：字体渲染管线 |
| **std_shape bank（strong形变）** | 4090/48：`assets/u100_pretrain_20261024/std_shape_bank.pt`（约2.8GB） | 配对校验=bank内`source_index_sha256`须等于本机store的`index.csv` SHA | **本地重建（见下）** |
| tables（char/font/callig remap） | `assets/u100_pretrain_20261024/tables/` | KB级JSON | 从4090复制（映射文件随数据定义，KB级直传可接受）或按store索引重建 |
| 评测CSV（S组过程筛选100张） | `assets/u100_pretrain_20261024/validation_val100.csv` | 行数=100 | 重建：从eval池抽样并固定 |
| 187字终评CSV | 48：`exp-std/csv/eval200_fixed.csv`（187行） | — | 重建：字符面板生成脚本 |

### std_shape bank 重建配方（2026-10-27在48实测通过）

store 的 `index.csv` 两机一致 ⇒ 48 本地重建即同协议，无需传 2.8GB：

```bash
# 1) 确定性重渲256px raster；逐位BOX下采样校验store 64px图，任何不一致直接失败
python -m tools.u100_pretrain.build_rasters \
  --store assets/generic48_kxl_top10_20261022/std_bbox64 --out /tmp/rasters_top10.pt
# 2) GPU strong形变bank（seed=90，8变体×3档，FP16），source_index_sha256自动继承
python -m tools.u100_pretrain.precompute_bank \
  --raw /tmp/rasters_top10.pt \
  --store assets/generic48_kxl_top10_20261022/std_bbox64 \
  --out assets/u100_pretrain_20261024/std_shape_bank.pt
```

GPU占用分钟级；build_rasters为CPU渲染约万五千键。**不要**用别的store（如48的`exp-std/data/std_soft_glyphs_v1`）构建的bank配本store——`StdShapeDataset`的配对校验会正确拒绝（2026-10-27实测拦截过一次）。

## J组协议资产（Deep85，仅48）

| 资产 | 路径 | 说明 |
|---|---|---|
| Deep85 U-Net 85k EMA | `assets/results/unet_deep_sym4_114m_60m/20261019-011647-Unet-flow/checkpoints/0085000.pt` | SHA `f80304d7…`；J组统一起点 |
| 未增强26,002行CSV | `assets/style_matrix_20261027/deep85_decoder/48_v2/train_unaugmented.csv` | 由原始77,823行CSV滤除`aug`生成（`joint/prepare.py`），SHA `935cc552…` |
| 原始Writer remap | `assets/triple_tables_best_minimal/callig_remap.json`（53→0…9001→9） | 不可用P2 canonical读Deep85书家表 |
| 图像损失校准 | `…/48_v2/calibration.json` | image_weight=0.0212917472；复用不重算 |
| VAE | `pretrained_models/sd-vae-ft-ema`（两机） | scale=0.18215、shift=0；冻结部分指纹`01a66068…` |

## 历史教训（登记为规则）

- 2026-10-27：为对齐S组bank曾启动4090→48的2.8GB中转（4090上行~440KB/s，需1h+）——错误做法。正确做法是上节本地重建，分钟级完成且`source_index_sha256`自动一致。
- 传输仅接受的例外：KB级映射/清单文件，且确认无重建脚本时。

## 实验结果跨机备份例外（2026-10-27）

用户明确要求将48的重要实验结果与历史关键checkpoint下载到本地。checkpoint属于不可重建的实验产物，因此允许传输；可重建的latent、STD bank、VAE、数据集与逐样本PNG仍排除。白名单见[48备份清单](ANALYSIS/remote48_backup_20261027/manifest.json)，总量18.65GiB；结果配置、日志、指标和poster压成69MB元数据包，避免复制大量零散文件。目标目录在仓库外`G:\DiT-48-artifacts-20261027`，不会进入Git。

完成状态（2026-10-28 12:42）：11/11项、20,020,117,802 bytes全部落盘并逐项通过登记尺寸核对，`G:\DiT-48-artifacts-20261027\completed.json`已生成。该状态只证明传输完整性，不替代checkpoint内部加载测试；S组新50k与J组12k不在首批白名单内。

## S/J 全面评测资产（2026-10-28 16:30）

- 本地报告根：`ANALYSIS/style_repr_injection_matrix_20261026/full_eval_20261028/`。
- `raw/<arm>/batch.csv`来自各远端评测目录的逐样本表；`geometry.json`由现有生成/GT PNG在远端CPU确定性重算，包含笔宽、结体、重心、BSD与三阈值2px容差骨架F1。
- 原始单模型poster镜像位于`ANALYSIS/style_repr_injection_matrix_20261026/progress_posters_20261028/`，共25,238,176 bytes；跨模型poster为`S_comparison.png`（2,181,795 bytes）和`J_comparison.png`（1,400,038 bytes）。这些>1MB图片不纳入Git，只在报告登记路径和大小。
- 该传输仅含小型CSV/JSON和评测PNG，不含checkpoint、latent shard、STD bank或数据集；生成数据仍以远端评测目录为事实来源。

聚合更新（21:30）：S7的`result.json`、逐样本CSV、CPU几何统计、独立Writer JSON及单臂poster已拉回；跨模型S海报重生为包含S0–S7的8臂版本。规范入口为`docs/1028/`，其中大于1MiB海报在`manifest.json`只登记path+size，小型Markdown/JSON登记SHA256。没有传输S7 checkpoint、latent、bank或训练数据。
## 2026-10-29 15:46 暂停扩展并汇总

按用户要求暂停H0/H1实现与启动；双机controller和later观察器SIGSTOP，当前S11训练、S9评测子任务保留，之后不再自动接下一实验。4090 S9已完成50k：val100 SSIM0.59814/LPIPS0.34543/Ink-IoU0.27672，未超过S0；48 J4–J7各5k高度重合，Decoder晋级为空，S11约44.3k/50k，纯训练剩约1.2h。共享训练面板方向cosine约0.886不是留出风格泛化证据；187字差分n_cells=0。完整数据、实际读图、边界及暂停PID见[10-29汇总](docs/1029/RESULTS_AND_PLAN_REVIEW.md)。旧自动队列ETA暂不适用，恢复前重新定计划。

## 2026-10-29 eval_unpaired_v1资产

新结果根：两机 `assets/eval_unpaired_20261029/`；本地紧凑统计、校准图和报告：`docs/1029/eval_unpaired/`。`manifest.json`登记模型/CSV/样本身份，`reference_rows.json`和`*_features.npz`可由同源图片与冻结网络重建；大文件登记path+size，小文件保留SHA。

参考库来自同源p2_train.csv，按writer×script及source/char抽样，每槽最多160，检索排除同字符，K32/64/128不足者显式无效。MMD属于Train-reference，不是独立作品留出；dataset-source不冒充作品来源。

官方pyiqa0.1.16权重分别下载至各机 `~/.cache/torch/hub/pyiqa/`；Clean-FID官方Inception位于各机`/tmp/inception-2015-12-05.pt`。训练Torch未升级，依赖安装在独立eval-unpaired-env。历史Pixel D1仅在4090的`scratch/writer_pixel_d0d1_20261016_01/assets/D1/best.pt`找到，原网络源码SHA核对通过。无两训练机间模型/PNG互传；仅下载KB级统计包与172KB校准JPEG至本地。
## 2026-10-29 书写领域指标首轮

已完成缓存特征上的Style-FID/KID、Writer Verification池化AUC/EER、书家宏平均检索mAP，以及k=5 Density/Coverage；两端complete均存在。按用户要求先交付已算指标，暂停扩展实现。官方HWD、CHAED/TabNet尚无分数，不混入结果表。[已完成指标报告](docs/1029/domain_metrics/REPORT.md)，原始统计在同目录及远端`assets/eval_domain_20261029/`。S5的E-G身份核验点估计最好；S7池化Style-FID更低但身份核验不是最好；J2分布有小幅改善，J4–J7仍接近。未进行新生成器训练、未清理权重，无GB级跨机传输。
## 2026-10-29 focused85k数据契约

三模型原50k训练CSV SHA、seed90及B512已跨机核对一致；每模型追加17,920,000样本曝光。不新建训练数据、不改STD/VAE、不传GB权重。新计划输入封存位于各有效根`inputs.json/ready.json/plan.json`；>1MB资产按path+size封存，小文件校验SHA。

本地`docs/1029/style_focus_85k/evidence/`保存三份既有query统计与两机inputs（均KB级）。三种配对区间见同目录上层`paired_verification.json`。新终点生成统一187字×3seed；共享训练字面板只作诊断。

## 2026-12-03 foreground-FM与评测覆盖

3090 `assets/flux-full/posttrain_1203/foreground_occupancy_32.npz`128,470,070bytes：124486行×32×32uint8+int64 img_id，按CSV行ID绑定；target256PNG一次CPU8×8池化生成，无图片/latent新增hash。训练仍124486图/15499格/9槽。eval200：80zero中46来自5个未训练Writer×Script槽，34来自训练槽内zero；61低支持/59高支持。eval不含王羲之·行(训练12596行)。[面板审计](assets/posttrain_1203/current_panel_audit_20261203.json)、[foreground结果](assets/posttrain_1203/current_result_report.json)。control及foreground-alpha2均已正常发布103k端点。


## 2026-12-03 · GT极性与Klein清洗样本复核

eval200的欧阳询楷书“乘”img204638（idx19）同一原图/归档图/三臂保存GT均为黑色拓片底、白色字；本轮sidecar仅对该行做冻结反色敏感性重算，不改官方GT、指标CSV、训练PNG或训练清单。结果见[极性与来源链审计](docs/122/07_POLARITY_AND_CLEANING_AUDIT_20261203.md)。冻结极性后全局趋势几乎不变，“近空字”结论撤回，但alpha2过墨及LPIPS/SSIM退化仍在。

按当前`train_weighted_50k.csv`同一row重读source/selected/final目标，抽样发现ID1000026“一”、381561“托”、404857“务”有较大源/目标变化。进一步查看J盘V4 tar发现381561“托”和404857“务”在早期输入阶段已极淡/近空，现target可能是成功修复；1000026从“一横”变多笔仍需核对。源/目标取自同CSV行，未见按列排序join错配，但最早扫描及cleaning journal未找到，语义仍未定；不得自动反色、修复、剔除或替换训练资产。Klein README既有说明也指出结构可能变化；以上仅登记审查候选，需先回溯最早来源并冻结人工身份判断。alpha=.5探索训练从原100k父权重开始，结果待评。


后续同ID历史证据：原始灰度scan381561本身已是言旁託，旧bin阈值版弱至OCR託→記；CSV literal为托。404857灰度源是務、CSV literal为务。source selector早期已输出简化literal，历史二级OCR又使用OpenCC T2S后再比对，不能把“简体匹配”解读成literal字形一致。历史OCR结果指向不同cohort，不覆盖current full数据。后续audit须并列literal OCR、T2S结果、CSV标签且只供人工复核，不自动改标/删除。current manifest未改。详见07审计补节。


2026-12-03 20:30: foreground alpha=.5 continuation completed from original100k parent; no training CSV/data changed. The preexisting 128,470,070-byte occupancy cache remains unchanged; new103k checkpoint/evaluation outputs are on3090. Results: global ink IoU rises, SSIM/LPIPS worsen and soft-ink ratio reaches1.043, so model rejected/inconclusive. Original/source label literal normalization ambiguity (托/託, 务/務) remains a data-schema question; do not silently OpenCC-canonicalize. Current full training manifest and PNGs preserved.


## 2026-12-03 · literal OCR triage of a frozen current-target sample

On the3090 host CPU only, PP-OCRv5 compact evaluated144 frozen non-cursive current `train_weighted_50k.csv` rows across eight available writer/script slots and flux/new cohorts, 720 stage/view tasks total. Target gray view:105 literal CSV-codepoint agreements,18 literal disagreements,21 low-confidence cases. Pilot deliberately enriched a14-row low-input-ink tail (0 high-confidence label agreements); it cannot estimate full-dataset error prevalence. Raw grayscale frequently restores traditional codepoints 託/務 while earlier metadata uses simplified 托/务; current targets381561/404857 remain low/ambiguous OCR. No auto-edit/deletion or training-manifest changes. OCR output, stage provenance, CPU protocol and manual-only decision boundary: [07 audit](docs/122/07_POLARITY_AND_CLEANING_AUDIT_20261203.md).


2026-12-03 22:58 CST（**source审计与fixed16诊断批次身份预检**）：固定28候选图与已保留的22张raw扫描目视核对；6行`new`原始输入缺失，当前full-clean生成journal及原作目录元数据未找到，因此source真实性和简繁标签合同仍未定。未改图片、标签、manifest或latent。冻结16行mechanism诊断批次，经3090 host CPU核实CSV→256PNG→latent shard ID/name索引→STD字面`(script_id,character)`→模型remap一致，且与eval200/fixed28零重叠。未读取latent values、不哈希图片/latent/权重。具体冻结身份与限定见`assets/posttrain_1203/decoder_gradient_fixed16/{spec,audit}.json`。

2026-12-07 在线推理复用 4090 现存 assets/top8_merged_20261127/std_bbox64、assets/new8_20261115/font_remap.json 及 VAE9k；未复制或重建数据资产。

2026-12-07 推理补充资产：4090 `assets/serving/std_bbox64_8105_v1/` 由 `tools/gradio_ui/build_full_std.py` 在服务器 CPU 本地构建；旧 `assets/top8_merged_20261127/std_bbox64/` 保持原位，13,302 个旧 PNG 逐文件字节比较一致。以 `tools/charsets/std_8105.txt` 的 8,105 个 literal 字为边界，对 raw script 0/3/8 新增 14,942 个键，合计 28,244；构建时 `StdSoftGlyphStore` 检查 24,315 个应覆盖组合无缺项。`index.csv` 附每个新增字形的字体来源；`provenance.json` 记 charset/base index SHA、字体级联、几何和极性。仅供当前在线推理，新键字体近似并非训练源字形；未改训练 STD/标签。

## 2026-12-12，3090 几何缓存与 WC 清单

3090 的 `/root/Workspace/DiT/runs/kg_s4_agile/cache/geometry_structure_v2/` 有两份 int8 [124486,5,128,128] 映射文件，结构张量方向场，完成和有效行均为 124,486。源表 `assets/flux-full/train.csv` 经远端 `runs/kg_s4_agile/infra/prepare_rows.py` 关联 7,812 个标准字键，在隔离目录反色至白底黑墨，再用 [build_memmap](tools/geometry_memmap/build_memmap.py) 从 `cache/rows.csv` 重建到新目录。metadata 登记该中间表 SHA256 为 `7435f2af9f9c726856f8bf4be811085cf04e1870df2be04485b4faf74f8a0cbb`。

按来源和作品列表组成 320 组，11,214 行缺作品名。训练与验证分别 115,901、8,585 行，manifest 来源组 ID 交集为零。排除单作者草书后为 113,480、8,564 行。跨书家判决实际覆盖 393 个字与书体组合、5,371 行和 25 个来源组。来源编号以 manifest 为准。

独立目录 `/root/Workspace/DiT-wc-20261211/assets/writer_supervision_top8/manifests/` 的 train、val_source、test_source 分别为 19,687、1,409、1,464 行。旧 VAE 文件名与新划分不一致，详见 [复核记录](1212.md)。

## 2026-12-12，3090 原扫描二值训练集

`runs/pred_bias_1212/raw_binary_v2/` 从 `data_audit/manifests/master.csv` 的 `raw_scan_path` 重建全部 124,486 张。原图二值 256² 白底黑墨，长边 216。全量回读验证，22 张低对比旧失败样本非空。训练目标只用原图。修订 250 行的字面与字符 ID，保留图片 ID、书体、书家和行序。`train_corrected.csv` 有 7,681 个字与书体组合，全部通过 STD 路径和 ID 映射检查。重建见[二值化、标签与命令](docs/pred_bias/binary/README.md)。

`runs/pred_bias_1212/glyph/` 中的灰度图和三视图向量用于排查清洗错误，早期 `xing/source/mixed` 采用 19,385 行训练、8,900 行留出。生成模型使用全表，不能沿用该留出结论。

2026-12-12，3090 assets/clean7，102,508 张楷行原扫描二值图，7 家 8 槽，6,212 个 STD，264 行改标，8 个潜变量分片。训练加载覆盖 100%。[复现与抽样](docs/pred_bias/clean7/README.md)。

2026-12-13，4090 的 assets/clean7 复用同机 Font-S4 的 clean7_3090_snapshot 图像与 STD。训练清单、修订表、STD 索引及 VAE 权重摘要与 3090 一致。102,508 张在 4090 本地重编码，7 个分片已回读。

2026-12-13，3090 的 pred50k 推理使用 clean7 训练 STD、std_bbox64_cjk_v2 和字体补字。实测含 𠮷龘靐 的 87 字全部返回。


2026-12-14 ModelScope清洗数据备份（`kiritoFDxy/callig7`，公开仓库）：
- 已提交并核对文件数/字节数：`clean7`（102,508）、`binary_v2`（124,486）、`new8_clean`/`new8_binary`（各16,228）、`v4_merged`（138,148）、`v5_train`/`v5_final`/`v5_final2`（各124,486）、`pure_clean`（68,384）、`flux_full`（124,486）、`clean_v2_57k`（57,074）、`klein_quality256_capacity`（16,228）、`audit_v2`（48,573）、`audit_v1`（72,383）、`p7_clean`（72,349）。
- 15版已上传。前14版逐版文件数、大小和manifest SHA256核对通过；`flux_full`由4090直传，ModelScope重新写入ZIP容器元数据导致容器SHA变化，但25个图像分片共124,486/124,486张逐图与4090源数据匹配。总云端逻辑大小约41.08 GB。每版含相对路径 `train.csv`、图像分片及 SHA/大小 manifest，不含 latent。
- 本机清洗图像/latent副本已清理；ModelScope已验证的15版可从该仓库恢复。clean7原有4090/3090副本仍原位。4090临时上传目录已删除。
