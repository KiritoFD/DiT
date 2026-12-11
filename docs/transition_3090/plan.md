# 执行计划

## 目标与调度

完成3090部署验收、40万级书法数据备份、4090历史资产瘦身和全仓文档重构。`progress.md`是唯一的全局进度台账；本计划只维护范围、硬约束和验收门。当前工作树包含已完成的代码与文档收敛变更。用户于2026-12-11明确授权把完整代码/文档提交并推送到公开origin/main；本轮不得重置或清理未跟踪的用户资料，只排除权重、运行缓存、检查过程产物和过期下载脚本。

采用总控Agent与4条互不冲突的活跃工作线：4090磁盘清理、3090运维验收、数据/资产瘦身、文档重构。活跃代理不足4时，按剩余任务补位；共享manifest和progress由总控统一校核，删除批次由唯一owner执行。

## 硬约束

- 用户当前明确限定为磁盘文件操作：不检查、停止、重启、升级、修改或以其他方式触碰4090的任何进程、服务或GPU。不得运行`ps`、`/proc`、`nvidia-smi`、`tmux`、`fuser`、`ss`、`curl`或服务健康检查。部署健康信息只引用历史采样并注明时点。
- 3090当前S4服务与SSH授权不动；不得改写`authorized_keys`或轮换密钥。
- 跨机大文件只能4090→3090直接SSH传输，不经本地中转；已验收的40万级数据备份不重复制作。
- 旧`/root/Workspace/xy`默认清理。用户已明确：只要3090已有副本，4090源副本可以直接删除；3dtex由用户明确授权删除，3090上的临时副本也已删。新工作区`/root/Workspace/DiT`不在删除范围。所有传输都必须4090到3090直传，不经本地中转。
- 删除登记到唯一`docs/maintenance/cleanup_manifest.csv`，按事务批次汇总df增量，避免同一共享窗口重复计数。保留路径、身份、理由、逻辑字节和实测分配/df变化。
- 文档以`README.md`、`docs/method/`、`docs/method/experiments.md`、`docs/deployment/`和精简`docs/archive/`为正式入口；保留实验合同、指标、失败结果、来源和边界，删除重复叙述与低价值派生物。

## 阶段与放行条件

| 阶段 | 放行条件 | 当前状态 |
|---|---|---|
| P0 4090保护 | 当前指令仅允许磁盘文件操作 | 本轮不检查或触碰任何4090进程、服务或GPU；历史服务健康采样只保留在既有记录，不宣称本轮验证。 |
| P1 双机数据 | 3090唯一图片、source映射、索引与metadata全量校验 | UNIFIED_RAW备份PASS；原始manifest 412,169行，clean 393,486行，341,606张SHA唯一PNG |
| P2 3090部署 | API、模型身份、恢复、公网与双机一致性记录 | 本地/公网生成、槽位、异常输入与恢复脚本静态检查通过；低负载串行N=3、并发2及一次并发4均通过。OpenAPI schema匿名可见，客户端断连后已接受任务仍继续。服务端取消、cold-start p95、高并发压力、长稳和真实冷启动恢复未验证 |
| P3 磁盘清理 | 唯一DiT目录收敛与其他项目隔离 | `ChipDiff-main`、旧DiT/DiT_old/旧S5/closeout副本已清理。唯一`/root/Workspace/DiT`最后采样16.48GB，内含训练数据、三份S4 checkpoint、STD、stock VAE、代码与精简文档；flux-full其他历史run/检查点/评测和VAE9k已删除。train256与WikiArt v35数据已归并。WEAVE/ShanShui等目录未操作。服务/GPU不检查。 |
| P4 文档重构 | 规范结论和文件/字节下降可复核；链接与图录通过 | README/方法/实验/部署/归档已精简；docs数和总字节见[`final_snapshot_20261210.csv`](../maintenance/final_snapshot_20261210.csv)；457篇Markdown中1,828条相对链接及134条相对图片引用均有效，catalog 675项、image inventory 5,539项。transition仅保留TASK、plan/progress和README；binary S4结果迁入方法结果页，旧复现手册改为短索引并移除旧训练启动命令。 |
| P5 终验 | 磁盘终态、双机、数据、链接、Git状态和边界逐项记录 | Goal保持active。DiT和旧xy磁盘收敛已按用户规则完成；WEAVE等无关项目未动。3090冷启动/恢复、压力/长稳、完整双机seed矩阵仍未验；4090服务状态按磁盘-only边界未核验。D1c权重误删和runs_5050越界删除事故保留于manifest/方法说明。 |

## 最终验收与剩余阻塞

- 4090服务和原公网入口本轮未触碰；最新状态未核验，遵守用户磁盘-only指令。
- 3090独立服务、本地/公网认证生成、支持槽及异常输入通过；恢复命令经审阅可执行，密钥不出现在仓库。
- 40万级数据备份SHA、唯一图片集合、来源映射、元数据及索引通过。
- 4090Workspace顶层只留一个DiT相关目录`/root/Workspace/DiT`，旧closeout archive已删；其中仅保留训练数据、三模型部署合同、VAE/STD和代码文档。WEAVE及其它项目目录完全不触碰。训练数据目录链接和数量已校验。
- `data/skel`与`data/top10_style23`的核心训练输入仍保留；`gt_mask_w7_train.npy`已按用户默认删除旧XY缓存，CSV、latent、原图和builder保留，未声称逐byte重建等价。
- `final_random_eval_20261206`下23份完成run的`validation.csv`按精确清单删除，逻辑6,622,066B/allocated6,971,392B，规范panel CSV和服务不变。
- 新误删incident：`DiT_old`十个明确RETAIN的v34 checkpoint丢失，完整恢复搜索未完。不得将其计入清理收益；若找不到精确副本，要从剩余证据明文注明损失和受影响的推理复算能力。
- 文档研究知识和成功/失败合同完整，文件/字节下降可量化，内部链接与索引通过；不把UNKNOWN当作已清理。
- 按用户2026-12-11明确指令提交代码与正式文档并推送公开origin/main；保留本地模型权重、tmp构建目录和非项目文件，不纳入版本控制。

文档链接、索引与数据备份既有验收仍成立；本轮不对4090线上状态作健康声明。Goal未完成：3090高并发容量、p95、冷启动恢复、长稳、服务端取消及更多双机同seed矩阵仍待验；DiT中间结果清理已执行；剩余任务为manifest精确记录与校验、文档终验、最后Git与磁盘采样。

## 规范证据入口

- 部署：[`docs/deployment/`](../deployment/README.md)
- 磁盘批次与manifest：[`docs/maintenance/`](../maintenance/README.md)
- 数据备份验收：[`docs/deployment/data_backup.md`](../deployment/data_backup.md)
- 研究方法与结果：[`docs/method/`](../method/README.md)、[`docs/method/experiments.md`](../method/experiments.md)
