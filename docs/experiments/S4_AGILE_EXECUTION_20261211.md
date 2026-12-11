# S4 Agile execution contract, 2026-12-11

本文件把用户提供的六天单卡方案变成可执行、可审计的工作合同。阶段代码由独立 worker 实现，编排器只在 smoke、身份和证据检查通过后推进状态。当前仓库已有大量历史 S4、3090 和 4090 记录，历史快照不能替代本轮实时验证。

## 1. 当前边界

- 本轮目标机器是 RTX 3090。GPU、磁盘、服务进程和实际解释器必须在 Day 0 重新读取，不能从旧 `training.md` 或记忆推断。
- `/root/Workspace/DiT-serving-S4`（若现场存在）视为只读服务树。新代码和输出必须放到隔离 run root；服务 PID、端口和既有 GPU 作业不得由本计划改动。
- 父点优先检查 `pair110@110K` 的完整状态、`.pt.done`、size、step、参数组和 EMA；若只存在 EMA，则登记为新 optimizer 初始化，不冒充可恢复全状态。
- 数据优先级是本地搜索、确定性重建、最后才考虑小文件传输。GB 级传输不进入默认路径。
- 根台账已有长期历史：`training.md` 记录训练现场、吞吐、ETA，`ckpts.md` 记录权重身份/完整性/用途，`Data.md` 记录数据资产和重建配方，`Disk.md` 记录磁盘和清理门。四者的历史条目保留，不能把本轮计划写成已完成结果。

## 2. 阶段顺序与放行门

### Day 0, infra

交付隔离 run root、磁盘和 GPU 快照、父 checkpoint 合同、解释器版本、服务树只读证据，以及 state 初始记录。放行条件：可用空间至少 80 GiB（或记录真实不足及阻塞），父点字段检查通过，服务树无写入，运行目录可写。失败时只记录阻塞，不删除旧资产。

### Sprint 1, geometry and Fsoft

先审计已有 raster、STD、Fhard、manifest 和 source identity。实际审计发现原方向算法在±45°笔画中心线 U/V 模长为0，旧Fsoft五轮结果已记录在[S4_AGILE_RESULTS](S4_AGILE_RESULTS_20261211.md)并禁止用于C2/F1。结构张量切线双角 v2 已通过 0–165°、每15°方向 smoke，v2真实缓存已完成124,486行，新Fsoft从头训练中。后续必须先检查 9 槽真实来源方向面板及极性候选，再将该版本作为 C2/F1 数据源。输出为 `manifest`、128x128 五通道定义 `[I,S,U_tilde,V_tilde,D]`、int8 memmap、`valid_bitmap`、属性表和可恢复写入记录；过滤规则必须可复现并记录行级原因。Fsoft 训练入口支持只读已完成行的流式读取，先 smoke，再固定短预算，最后才允许全量微调。放行条件是 shape/dtype/row identity 校验、非空有效行、梯度 smoke 和一张真实来源的原图/Fhard/Fsoft 面板；不能用随机 synthetic 结果替代。

### Sprint 2, C2 critic

C2 已有真实缓存 reader 和单作者槽过滤。怀素草书为单作者槽，2,442行不参加槽内 CE，保持原始缓存并留给待实现的怀素原型项。真实 16 样本 v2 几何 batch 的三分支 CUDA BF16 forward/backward 已通过，完整 25 epoch 训练尚未开始。C2 必须有物理阻断的 `E_G`、`E_T`、`E_B`。`E_G` 只接收目标与 STD 特征的差分/乘积，不能把目标特征直接接入分类头；`E_T` 读取 `[S,U_tilde,V_tilde]`；`E_B` 通过方向/端点高曲率 patch 做无序池化，避免绝对坐标捷径。训练入口必须记录数据切分、seed、槽内 CE/rank、属性损失和怀素原型项。放行条件是真实 batch 的 forward/backward smoke、冻结参数无梯度检查和预声明的 val 2AFC/字符探针结果。未训练或未达到门槛时状态为 `blocked` 或 `validated`，不能写成冻结完成。

### Sprint 3, S4-G3 route

在现有 U-Net 接口边界上增加零初始化的 `A_G/A_T/A_B`。时间窗、学习率组、梯度预算和高 t 回读都要以配置或显式函数记录，不能散落 magic number。辅助分支使用冻结 VAE/Fsoft/C2/尾步，但保留预测输入梯度；冻结参数 `grad is None`、三个适配器均有限且非零是启动硬断言。每 2,500 步的固定面板和 RMS 比例是观察证据，不是自动美学结论。5K 止损门只决定是否继续当前臂；红灯保留 checkpoint 和日志，从父点另起结构修正。

### Sprint 4, Field-FM spike

复用 Sprint 1 cache，固定两个臂：F0 生成 `I`，F1 联合生成五通道。F1 的背景加权、低 t 模长和 SDF 符号正则必须在 loss 中可见并可独立记录。预算上限为 10K steps/臂，先 smoke 后短跑。Go 条件是同 seed、同输入、同采样协议下 F1 细笔和锋芒肉眼明显优于 F0，并至少打平 256² VAE 管线；否则归档 spike，不把负结果写成架构失败的普遍定论。

## 3. 证据与状态合同

每个阶段都写 `state/progress.json`、`state/findings.jsonl` 和对应日志。状态只能按 `planned -> active -> blocked|validated -> complete` 迁移。`complete` 需要 artifact、命令、输出和身份记录；进程存活、文件存在、GPU 空闲或预估 ETA 都不是完成证据。每条指标同时记录 dataset/manifest、seed、checkpoint、采样协议、GPU、代码 revision 和是否独立留出。

大于 1 MiB 的权重、cache、poster 和 latent 在 ready 记录中只写 path 与 size；KB 级 JSON/CSV/manifest 保留 SHA256。原子发布使用临时文件后 `os.replace`。中断或异常保留最后有效 checkpoint、日志和 `.tmp` 诊断，不能覆盖唯一副本。

## 4. 编排节奏

1. 每个 worker 先读现有接口和数据登记，再写独占文件并跑 smoke。
2. worker 完成后在 state 中追加 finding、validation 和 commit；编排器检查 `git diff`、命令输出和文件身份后才切换下一阶段。
3. 每轮只接受一个结构性变更，避免把速度、损失和数据协议同时改变。连续两轮无新证据时换结构方向；连续四轮仍无证据则标记阻塞并保留现场。
4. 训练/评测长任务必须有持久日志、原子 checkpoint 和外层心跳。守护脚本只负责确认存活、重启同一任务或记录阻塞，不能清理别人的进程和资产。
5. 根台账更新采用“日期、机器、run_id、真实步数、父点、数据合同、运行状态、产物、验证、结论边界”的格式。每次状态切换都引用本计划和对应 state 记录。

## 5. 预声明的结果分类

- `measured`: 有可复核 artifact 和命令输出的实测值。
- `validated`: 代码/数据合同通过 smoke 或短预算，但尚未完成目标训练。
- `hypothesis`: 方案中的预计吞吐、显存、时间或质量目标，未测前只能如此标记。
- `blocked`: 外部资产、环境或硬断言阻止继续，必须有原始错误和恢复点。
- `complete`: 只在阶段门和证据链全部满足后使用。

本轮不能把方案中的“约 3–5 小时”“约 1.5–2 小时”“肉眼明显胜出”等预测写入实测结论。所有视觉门必须保存面板和样本身份，所有指标门必须保存逐样本或聚合原始数据。
