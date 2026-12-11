# 迁移与训练工程审计证据索引

审计范围：预训练与迁移（U100、P125、A/B/C、K、S4/S5）、优化器/LR/恢复、硬件和训练吞吐。阅读对象为仓库内可用原始 spec、resolved config、初始化/完成JSON、JSONL日志、远端只读设备查询，以及对应研究报告。训练/评测未启动，原始文件未修改。

摘要与经过证据审计的路线结论见[预训练与迁移](../training/pretrain.md)、[训练策略与恢复](../training/training.md)、[硬件与实测吞吐](../models/capacity_and_compute.md)。以下表格里的源路径相对仓库根。

## 已读取的关键原始文件

| 证据 | 实际读取内容及用途 |
|---|---|
| `rescue_4090_20261105/small/_rescue_small_20261105/p125_20261030/specs/{P0,P1,P2,P3A,P3B}.json` | P125真实段配置、R2/I3身份、47 slots、数据和LR字段。该目录为救援证据副本；`_upload`副本仅作重复备份，不重复计数 |
| `rescue_4090_20261105/small/_rescue_small_20261105/p125_20261030/execution/runs/{P0,P1,P2,P3A,P3B}/completion.json` | P0 51,323/100k stopped；P1 5k、P2 15k、P3A/B 20k实际边界与终点SHA |
| 同上 `initialization.json`（至少P1）及`resolved_config.json`,`train.jsonl` | P1从50k p1_init桥权重开始；真实阶段运行与LR轨迹。P1记录迁移source step 50,000 |
| `.../p125_20261030/serial.log`、`plan_a.json`、`plan_b.json`、`plan_c.json` | 计划stop=50k及p1_init生成时源SHA/step记录；计划与run越界差异 |
| `rescue_4090_20261105/small/_rescue_small_20261105/abc_20261031/specs/{A,B,C1,C2}.json`、`abc_20261031/execution/runs/A/completion.json` | A从P3A内部20k、LR restart和配置；A实际43,429/45,000 stopped，SHA绑定 |
| `assets/p0_s4_ft/migration_plan.json`、`docs/1031/P0_TO_S4_MIGRATION.md` | 333 backbone、18 R2继承、16 I3丢弃、12 I1新建；迁移dry-run未接入/未训练 |
| `assets/remote96_rescue_20261122/report_1123_source/repro/top10/{resolved_config,completion,initialization}.json`、`train.jsonl` | S4实际50k scratch、配置身份、时间和实测速度 |
| `docs/TRAINING_RECIPES_S4_S5_K.md`、`docs/1130clean/01_K_S4_S5_recipe_archaeology.md` | S4/S5/K异名映射、矩阵结果、资产归属与协议限制；用于解释，不让总结覆盖原始记录 |
| `tools/generic_pretrain/README.md`、`tools/u100_pretrain/README.md`、`tools/u100_pretrain/run_p1p2.py` | 48M配置计划 vs U100实际114M P1/P2流程；采样和null Writer合同 |
| `ANALYSIS/p1p2_writer_aware_20261025.md`、`docs/1031/03_TRAINING_TRANSFER_AND_DECODER.md` | U100对照指标、P125迁移曝光估算、LR错误、未完成比较 |
| `assets/style_matrix_20261027/status_20261027_0048/{48,4090}.json`、`docs/experiments/2026-10-17-dual-node-progress-and-next-steps.md` | 时间绑定profile/设备识别与硬件工程史 |
| `assets/infra_profile_20261017/summary.json`、sync/async日志、`docs/infra-1015-measurements.md`、`docs/infra/runtime_20261017.md` | REPA异步预取和guided compile的短profile数字、数值边界 |
| `docs/HANDOVER_20261115_96_new8.md`、`assets/remote96_rescue_20261122/status.json` | 96配置、GPU型号历史记录、new8从零训练语义和本次rescue元数据 |
| `assets/top8_merged_v4_20261127/s4_top8_merged.json`、`assets/top8_clean_v5_train_20261128/spec.json`、`switch_status.json`、`assets/progress_flux_full_restart_check_20261130.json` | Top8 V4/V5 continuation身份、训练语义和带时间戳的3090状态 |
| `assets/posttrain_1203/remote_snapshot_20261203_1337.json`、`assets/posttrain_1203/bench_4090.json`、`stop_evidence_20261203_1407.json` | 3090实际型号记录、步骤速度/显存和后训练profile耗时 |
| `tools/style_matrix/runtime/{common,train}.py`、`src/train/ema.py` | 目前可读的optimizer构造（fused AdamW）、LR字段、RNG/optimizer/EMA恢复逻辑和运行时验证边界 |
| `ckpts.md`、`training.md`、`Disk.md` | 近期S4 Top8、3090训练与远端证据定位；这些文件当前存在用户未提交修改，只读使用 |

## 可用结构化run registry提示

不要再造第二份重复ledger。已有资产含：

- `assets/ledger/runs_all.csv`：36条历史run snapshot，不是全项目run总数。
- `assets/ledger/points_all.csv`：616条历史评测点，不是616个独立模型。
- `tools/all_experiments_eval.json`：278条旧异构评价；按各自协议/实现解释。
- 多段run目录内的 `resolved_config.json`、`initialization.json`、`identity.json`、`train.jsonl`、`completion.json` 与 `.pt.done`：较新实验的直接身份和状态依据。
- `rescue_4090_20261105/small/_rescue_small_20261105/` 包含P125/ABC救援spec和运行边界；不要把 `_upload/small_tree` 同内容备份算第二次run。

统一实验台账应从这些索引与真实run目录合并，不从文档run名称直接生成独立试验数。

## 必须带到方法文档的勘误

1. P125计划与下游身份以P0@50,000为分叉基点，但救援包中的P0 completion为51,323/100,000且stopped=true；报告二者各自含义。
2. P0→S4仅dry-run；“迁移接线验证”不能写成“迁移训练完成/有效”。
3. P3B名义E-G没有实际辅助梯度（eg_skipped）；不可将P3B分数当E-G收益。
4. P75旧style LR映射字段错误，实际回退legacy 1e-4；ABC修复同时更改多项，A首点评测不可单因果归因。
5. P75/P125内部steps、外部累计steps、文件名历史标签要并列保存。
6. P125的“S5”文字别名≠matrix64 S5；K为47-writer R2×I3；matrix64 S5为10-writer R3×I1 scratch。
7. 48旧节点目前proc读到RTX4090，但NVML失败；96的现时连接失败。显存和机器状态按快照时间标证据等级。
8. Top8 V4 config内`compile=true`而identity contract声明`compile=false`，仅凭这两字段不足以确认实际compile模式；要以实际resolved config/train启动日志裁定。
9. A/B/C当前证据中A只有43,429 partial stop，B/C没有可确认完整终点评价，不能因spec或队列计划称全实验完成。

## 给统一experiment ledger的字段与状态建议

沿用用户任务书中的基础字段，不重做第二张专门run表。为了恢复本审计里的初始化链与训练合同，建议在主ledger增加或明确以下列：

| 建议列 | 内容 |
|---|---|
| `run_id` / `alias_of` | 用唯一run身份区分同名P75/S5；K是ABC-A实际run的模型别名，不重复算一条训练 |
| `parent_run_id` / `parent_checkpoint_sha256` / `initialization_mode` | 明确scratch、resume、EMA warm-start、阶段部分迁移，以及真正的父权重 |
| `planned_start_step` / `planned_stop_step` / `actual_start_step` / `actual_stop_step` | 区分阶段内部step与系列累计更新数；历史名称里的P2@120k不能代替两列数值 |
| `requested_stop_step` / `stopped` / `exit_code` | completion实际边界；51,323/100,000与43,429/45,000应显示为中断/提前停止 |
| `resolved_config_path` / `identity_path` / `initialization_path` / `completion_path` / `done_sha256` | 可由原始证据重新核验身份、继承及完成状态 |
| `lr_groups_actual` / `scheduler_restart` / `optimizer_state_restored` / `ema_state_restored` / `rng_state_restored` | 暴露P75字段错配及续训合同，不能只存计划学习率 |
| `sampling_contract` / `target_domain_fraction` / `writer_nonnull_fraction` / `pair_fraction` | 区分普通pair抽样、配对辅助loss以及真实目标Writer曝光 |
| `gpu_model` / `gpu_vram_mib` / `hardware_source_path` / `hardware_observed_at` | 每条实际训练归属，不从文档节点别名或评测metadata推断 |
| `evaluation_protocol_id` / `metric_impl_id` / `eval_manifest_sha256` / `valid_n` / `seed` | 锁定评测合同与版本 |
| `claim_scope` / `limitations` | 记录联合改变、缺seed、复用eval等归因边界 |

状态应采用任务书枚举，并以可核验completion/PID/log决定；另可增加`NOT_STARTED`表明已有spec或迁移dry-run但没有训练进程证据。`PLANNED`是研究建议或尚未封存执行身份的配置；`NOT_STARTED`是已形成可执行spec/ready identity、但日志中没有首个训练step；`QUEUED`表示可核验的队列已排到资源、trainer尚未起跑；`RUNNING`必须有新鲜时间戳/step。队列脚本仅存在不等于QUEUED。迁移dry-run另用`activity_type=TRANSFER_DRY_RUN`，避免和训练状态混淆。`PARTIAL`或`ABORTED`须同时填actual/requested stop和checkpoint标记；`COMPLETED`需actual stop命中合同且checkpoint完整，评测状态另列。

## 远端只读设备查询（2026-12-06）

- `3090`: NVIDIA GeForce RTX 3090, 24576 MiB。
- `4090`: NVIDIA GeForce RTX 4090, 24564 MiB。
- `48`: NVML driver/library mismatch；`/proc/driver/nvidia/gpus/*/information`报NVIDIA GeForce RTX 4090，显存总量本次不可查询。
- `96`: SSH连接拒绝；历史交接记录称2×RTX 4090 48GB。

以上查询为硬件身份只读，不启动任何训练、评测或GPU任务。
