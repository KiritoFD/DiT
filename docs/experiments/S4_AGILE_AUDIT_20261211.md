# S4 Agile Day 0 audit

**审计时间**：2026-12-11 22:xx CST  
**工作树**：`G:\GitHub\DiT`  
**范围**：只读检查本地代码/资产、现有 S4 训练与 critic/route 能力、可见 GPU/磁盘、远端进程与服务边界。未启动训练、未写入数据资产、未触碰 `DiT-serving-S4`。

## 结论

Day 0 的运行前提已经分成两类：3090 具备足够磁盘和可用显存窗口，但 GPU 上有正在运行的 S4 Gradio 服务，必须保护；本地工作站只有 8 GiB RTX 4070 Laptop，不满足计划中的 24 GiB 3090 训练预算。4090 SSH 可达且当前 GPU 基本空闲，但其 `/root/Workspace` 只有约 786 GiB 可用，根 overlay 只有约 51 GiB，可用空间和正在运行的 ShanShui 任务不能被假设为本计划资产的安全落点。

仓库当前**没有**计划要求的 `geom_128x5.mmap`、`valid_bitmap.npy`、`attrs.parquet` 或已落盘的 124,486 行五通道几何缓存。现有实现可以复用部分接口，但还没有 Sprint 1–4 的完整垂直切片：STD 增强仍是 `torch.load` 的 pinned bank，critic 是旧双头 latent critic，路由是已有的通用 representation/conditional route，writer classifier 和 post-train wrapper 是 2026-12-11 新增的未提交工作，不能当作已验收 C2/G3。

## 现场证据

### 工作树与边界

初始 `git status --short --branch`：

```text
## main...origin/main
 M tools/style_matrix/runtime/train.py
?? .agent_goal.md
?? docs/deployment/SERVING_STD_AND_SCREENING_20261211.md
?? docs/experiments/S4_WC_20261211.md
?? docs/pred-bias.md
?? src/unet/joint/writer_style.py
?? tools/writer_classifier/
?? tools/writer_posttrain/
```

这些改动属于其他工作，审计只新增本文件。远端 3090 的 `/root/Workspace/DiT-serving-S4` 是线上服务目录，不能作为开发写入目录。

### GPU 与磁盘

| 节点 | 观测 | 结论 |
|---|---|---|
| 本地 `ARCHER` | RTX 4070 Laptop GPU，8,188 MiB，总占用约 5,503 MiB；PyTorch `2.13.0+cu132`，CUDA 可用 | 只能做 CPU/小显存静态冒烟，不能承接计划中的 3090 主训 |
| SSH `3090` (`1616e754d275`) | RTX 3090，24,576 MiB；观测占用 5,587 MiB，GPU 利用率 0%；`/root/Workspace` 7.3T 总、4.1T 可用 | 满足主训练硬件和磁盘门槛，但当前显存占用来自线上服务，须先确认服务负载再排队训练 |
| SSH `4090` (`7a9405e8fb76`) | RTX 4090，24,564 MiB；15 MiB、0%；`/root/Workspace` 3.5T 总、786G 可用；根 overlay 1.8T 总、51G 可用 | 可读且当前 GPU 空闲，但存在 ShanShui 下载/VLM 任务，不能占用或清理其 GPU/资产；786G 也不足以无规划地放置多份 10.2 GiB 缓存和大 checkpoint |

3090 当前 `tmux` 会话包含 `dit_s4_serve`。GPU 计算进程 PID `664632` 正在运行：

```text
./venv/bin/python -u tools/gradio_ui/app_s4.py ... --port 7860
```

该进程载入多个 S4 checkpoint，约占 5.56 GiB，并伴随大量 TorchInductor compile worker。Day 0 不能 `pkill`、重启、改锁或复用该服务 GPU。

4090 当前可见的工作是 ShanShui 数据下载/VLM 相关 Python 任务和 Beszel 隧道，未发现本计划的 DiT 训练进程。该结论是现场快照，不等价于可随意使用整台主机。

### 数据与缓存

本地 `assets/`、`data/`、`DiT_ckpts_96/` 检索没有发现：

- `geom_128x5.mmap`
- `valid_bitmap.npy`
- `attrs.parquet`
- `manifest.parquet`（本计划所定义的 90/10 source-group split）

本地存在历史 manifest、CSV、PNG/latent 分片、`assets/posttrain_1203` 审计资产和 `DiT_ckpts_96` 救援目录，但没有可直接宣称为 124,486 行五通道缓存的同源资产。仓库既有 `src/utils/dino_cache.py` 的裸二进制 `np.memmap` 路径只针对 DINO 特征，不是本计划的几何场；不能复用其文件名或 shape 合同冒充几何缓存。

远端 3090 已确认存在 `assets/flux-full/runs/S4_top8_flux_full_100k/checkpoints/0100000.pt` 及 `.pt.done`（约 1.85 GB），但这不是计划文字中的 `0110000.pt` 证据；当前工作树没有该远端 checkpoint 的本地副本。远端现有路径和 marker 仍需在真正启动前按身份、大小和 `torch.load` 结构再次核对。

### 可复用代码与缺口

| 位置 | 已有能力 | 与计划的差距 |
|---|---|---|
| `src/train/std_shape.py` | `torch.load(..., mmap=True)` 载入版本 2 STD variants，pin memory 后随机采样；有 shape/监督互斥检查 | 不是 int8 连续 `np.memmap`，没有 `valid_bitmap`、坏图过滤、5 通道 `[I,S,U~,V~,D]` 或属性表 |
| `src/unet/style/representations.py` | 对 1 通道 STD 动态计算梯度、方向、宽度、端点、骨架等 16 通道几何表示；使用 SDPA token pool | 没有持久化几何缓存，也没有 `A_G/A_T/A_B` 三个零初始化路由和时间窗锁定 |
| `src/loss/critic_loss.py` | 冻结双头 `WriterBrushCritic`，latent writer CE/brush loss，strict STD lookup 和 coverage audit | 依赖 `.npz` bank 与旧 critic 接口，不是计划的 `E_G/E_T/E_B` 物理阻断 C2；没有槽内 CE/Rank/Huber/怀素原型完整目标 |
| `src/model/writer_style_geometry.py`、`writer_style_latent.py`、`writer_style_pixel.py` | 已有 geometry/latent/pixel writer 表征模型 | 现状是研究组件，不含 C2 训练合同、2AFC admission gate 或固定 val protocol |
| `src/unet/joint/writer_style.py` | 冻结 writer classifier 的生成端梯度预算，含 checkpoint config/marker 校验 | 是单一 writer CE 辅助目标，不能当作 C2 三分支或 G3 路由实现；代码中仍有训练热路径 CPU 采样/`.cpu().tolist()`，不符合本计划零同步主循环约束 |
| `tools/writer_classifier/` | 新的 8 writer/3 script 数据准备、训练、评估、atomic checkpoint 方案 | 目录当前未提交，尚无本轮实际训练结果、2AFC、E_B 字符探针或冻结 SHA admission 证据 |
| `tools/writer_posttrain/` | 能从 110K parent 封存 `S4-Control`/`S4-WC` 140K continuation spec，复用 `std_envelope_pair` | 不是三路低秩 G3；没有高 t 两步回读、C2 梯度断言、2.5K 固定 16 宫格与 adapter RMS 监控 |
| `src/unet/style/interface.py`、`src/unet/model.py` | 已有 writer/style conditional route、stage adapters 和 CFG 接口 | 现有 route 语义不能直接推断为计划的 G/T/B 时空路由，需独立实现并做 zero-init parity 验证 |

## Day 0 放行状态

| 门 | 状态 | 证据/动作 |
|---|---|---|
| 3090 可达、CUDA 与磁盘 | **通过（带服务保护）** | SSH、`nvidia-smi`、`df -h` 实测；训练只能排队到独立运行根 |
| `DiT-serving-S4` 只读隔离 | **必须保持** | 线上 PID `664632`、7860 服务和 compile workers 正在运行；没有做任何写操作 |
| 110K 父权重结构 | **未放行** | 现场只确认到 100K checkpoint marker；需要在 3090 逐字段核对目标 110K parent 是否含 `raw/ema/opt`，缺 optimizer 时显式重建 |
| 124,486 行五通道 geometry cache | **未开始** | 本地和已检索远端路径均未发现目标 mmap/bitmap/attrs |
| Fsoft/C2/G3/F0/F1 | **未开始** | 只有可复用旧组件和未提交 writer classifier/posttrain 工具，没有本计划的验收结果 |
| 训练守护与原子 checkpoint | **部分可复用** | 现有 post-train 使用 `.pt.done` marker 和临时文件发布；仍需为新 run 建独立 root、latest/里程碑策略和 heartbeat/state 文件 |

## 建议的下一步执行顺序

1. 在 3090 维持 `dit_s4_serve` 原样不动，建立独立的 `/root/Workspace/DiT/runs/kg_s4_agile/{cache,fsoft,critic,s4_g3,field_fm,state,logs}`，先写 `state/task_spec.md` 和 `progress.json`。
2. 先做资产检索和父 checkpoint 结构审计，再实现可断点的 manifest/geometry writer；不要把历史 `.npz`、latent shard 或 Serving STD 直接改名为新缓存。
3. C2/Fsoft/G3 以真实配置的最小 smoke 为放行点，所有结果记录 source/weight/data identity、设备、步数和失败 traceback；只有通过硬断言后才进入长训。
4. 训练前把 3090 当前服务占用、可用显存和运行根路径写入运行 manifest；任何停止服务或清理远端资产都属于额外授权动作，本审计没有执行。

## 可复核命令

```powershell
git status --short --branch
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version --format=csv,noheader
ssh 3090 'nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version --format=csv,noheader; df -h / /root/Workspace'
ssh 4090 'nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version --format=csv,noheader; df -h / /root/Workspace'
rg --files assets data experiments scratch tmp docs | rg -i '\\.(mmap|npy|npz|parquet|arrow|bin)$|manifest|attrs'
rg -n -i 'memmap|valid_bitmap|geom_128|Fsoft|Fhard|C2|Field.?FM|A_G|A_T|A_B' src tools scripts configs docs
```
