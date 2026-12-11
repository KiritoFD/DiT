# 数据与评测审计的证据清单

本次审计直接阅读下列仓库文件及有限3090只读元数据。数据审计用用户任务书E1–E6等级：E1 checkpoint/hash/resolved config/training log；E2逐样本CSV/JSON/manifest；E3真实运行代码；E4实验报告/Poster/人工审查；E5 README/计划/总结；E6推测。相邻本地旧证据表中的A/B/C写法是旧表自己的分类，不等价替换E1–E6。文档和快照不等于重扫图像或重算模型评测；冲突保留来源并标状态。

## 本次实际读取的仓库文件

| 证据 | 文件 | 等级 / 用途 |
|---|---|---|
| A | `Data.md` | 仓库数据账本；定位各阶段合同、3090 v2与full-clean边界。 |
| A | `assets/new8_20261115/summary.json` | raw 16,428行、15槽和来源构成；不等同binary表。 |
| A | `assets/new8_20261115/latents_binary/PROVENANCE.json` | binary训练latent行数、源CSV和S4 VAE合同。 |
| A | `assets/top8_clean_20261127/summary_v4.json` | V4原始candidate 130,912行，不等同merged V4。 |
| A | `assets/top8_merged_v4_20261127/PROVENANCE.json` | merged V4 138,148行、16,228 flux与121,920 new。 |
| A | `docs/1128/snapshot.json` | V5 124,486行、60672步checkpoint身份、CPU评测快照及分槽抽样。 |
| A | `docs/1201/evidence.json` | pure/full支持度、全量格统计、eval200协议及历史训练评测结果。 |
| A | `docs/1201/support_sampling_pilot_results_20261202.json` | 100k/control/sqrt采样试验结果、字符cluster bootstrap和non-independent标记。 |
| A | `assets/posttrain_1203/current_panel_audit_20261203.json` | 124,486行、九槽、eval支持和zero-support拆分。 |
| A | `src/eval/metrics.py`, `src/eval/metrics_ink.py` | SSIM窗、墨迹/骨架/组件指标实现。 |
| A | `src/eval/in_mem_eval.py`, `src/unet/io.py`, `tools/posttrain_1203/evaluate.py` | 评测路径、参数、身份校验、采样设置。 |
| A | `tools/top8_clean_v5/finalize.py` | V5 final2处理和eval exact overlap逻辑。 |
| A | `tools/data_audit/v2/g5_build_v2_manifests.py`, `g8_final_audit.py` | v2分级门槛、身份验证和报告字段来源。 |
| B | `docs/107/01_dataset_spec.md`, `docs/method/research/results.md` binary S4节 | Top10与binary阶段行数、支持度/槽位及VAE说明；旧报告已压缩为归档索引。 |
| B | `docs/data/00_ENV_AND_PLAN.md`, `01_P0_PROVENANCE_AUDIT.md`, `05_P5_TIERING_DEDUP_COVERAGE.md`, `08_G3_G4_VLM_V2_PIPELINE.md`, `09_V2_FINAL_DELIVERY.md` | 数据v2计划、完整审计记录、标记的质量边界。 |
| B | `docs/122/02_DATA_AND_PROTOCOL.md`, `07_POLARITY_AND_CLEANING_AUDIT_20261203.md`, `09_DATA_QUALITY_AND_CLEANING_20261204.md` | Top8支持分层、Unicode/OCR、full-clean审计局限。 |
| C | `docs/archive/system_notes/66_hcsu_wild_intake.md`, `docs/system/05_dataset.md`, `tools/analyze_hcsu.py` | 数据来源历史文字和HCSU dataset引用；不是当前下载/许可证证明。 |

## 3090只读原始元数据快照

2026-12-06通过SSH `3090`执行 `cat`读取现存文件；仅下载8个小型JSON，共19,864 bytes；没有枚举或传输图像、checkpoint或日志目录，没有运行远端训练/评测/清洗脚本。更早的3次clean.csv连接确实超时；后来另开只读短连接成功，对冻结manifest做CSV streaming metadata count。未读取/保存/下载clean.csv正文。

快照副本位于 [`data_raw/`](data_raw/)；捕获记录内含每份文件的远端绝对路径、文件尺寸和SHA-256：[capture_manifest.json](data_raw/capture_manifest.json)。其中包括：

- `v2_final_audit.json` 与 `v2_summary.json`：48,573 clean，Gold1,199、Silver47,374、Bronze75,912、Reject1；12 latent shards，10,680重编码、37,893复用；64行重编码/解码校验在交付文档记录。
- `p0_summary.json`：full-clean路径可达性、来源/槽位计数、exact duplicate和作品来源边界。
- `full_clean_audit.json`：0空白、56高墨量候选（ink ratio>0.45），不是人工质量验收。
- `full_clean_cache_complete.json`：full-clean latent shard身份/覆盖登记。
- `g3_vlm_pair_full.json`、`g3_vlm_trio_full.json`、`g3c_surrogate.json`：v2视觉筛查元数据和surrogate汇总。

远端`g8_final_audit.py`以全量master表计算`characters=4067`，自动报告文字曾把该全量值邻接在Clean摘要旁，不能移称v2 clean字符数。后续已成功通过一次只读SSH，对3090冻结`data_audit/manifests_v2/clean.csv`直接流式计数；清单**48,573行，`character`标签2,563个unique Unicode，`character_literal`也是2,563个unique字面值**，9个writer/script slots、9,223精确格、3,402 singleton格。输入为82,768,248 bytes，SHA-256 `8846f56b4479310823584b8327bf3b9a813575f9cbc0923cdca4be67386f6231`。该统计现在是可重复、manifest绑定的metadata证据；未保存CSV副本。

复核文件：[执行脚本](data_raw/clean_manifest_audit/stream_clean_manifest.py)、[原始stdout](data_raw/clean_manifest_audit/stream_clean_manifest.stdout.json)、[输入/脚本/输出哈希manifest](data_raw/clean_manifest_audit/capture_manifest.json)。脚本先流式SHA256，再按CSV `character` 与 `character_literal` 两列计数；没有重建/改变clean manifest、训练数据、latent、图像或模型。

## 已发现的历史口径差异

1. 2026-11 raw selection 16,437、raw manifest 16,428、binary训练表16,228分别来自不同阶段；其200行差额未按ID调和。
2. `top8_clean_20261127/summary_v4.json`统计130,912个清洗candidate；`top8_merged_v4.../PROVENANCE.json`是合并后的138,148行，二者不可混称V4总行数。
3. 早期报告中的书家×书体分布存在15槽或九槽两种合同；近期full-clean九槽未包含宋徽宗草书。
4. P0中的作品hash与工作目录数是不同字段（一个6,334、另一个316）；另一文档提及路径重算6,330。当前没有逐层桥接表解释差值，因此不把它们作为可比较的“作品数”。
5. Clean unique字符统计未知；官方MCCD/HCSU下载与许可状态未知；full-clean输出逐行journal和人工质量标签未知；跨作品/扫描train-eval隔离未知。
