# 4090 清理候选 checkpoint 路径引用审计

核查时间 2026-12-09（Asia/Shanghai）。本审计只读。源文件位于4090 `/root/Workspace/DiT`；候选身份取自本地 [cleanup manifest](../maintenance/cleanup_manifest.csv)，研究上下文见 [1205后训练结果](../125/01_STATUS_AND_RESULTS.md) 与 [checkpoint来源记录](../125/04_PROVENANCE.md)。

## 结果摘要

manifest 原有16个待复核 checkpoint。按本次路径/实验引用检查，14个中间节点没有发现独立评测节点引用或独立诊断JSON引用。两个106k节点各有一份小型诊断记录，保存该特定checkpoint上的条件表征/梯度数值。因此应把这两个checkpoint列为保留项，而不是只保留marker并删除权重。

4090 scoped text scan覆盖3,414个小型代码、配置、日志、文档和元数据文件，范围包括 `tools/`、`configs/`、`src/`、`scripts/`、两个run目录、`posttrain_1205/`、`posttrain_1206/`和当前专题文档。扫描发现 `train.jsonl` 对所有16步都有训练行，这些只是训练过程日志，不能解释为评测依赖。未在代码、配置、queue script、resume参数、评测路径或海报源中发现16个精确checkpoint路径的引用。发现的路径级引用均指向被保护的103k/110k节点，例如 `build_final_ckpt_manifest.py`、后训练queue defaults、训练resume defaults及poster评测目录。

4090 `/proc` 中所有可读进程的文件描述符与 `map_files` 已逐项核对，16个候选没有打开引用；未扫描失败的 `/proc` 进程目录。两条run内的 `.pt` 均是各自独立inode、link count=1，没有硬链接副本。3090 `/root/Workspace/DiT` 与专用 `/root/Workspace/DiT-serving-S4` 均未发现这16个候选文件。已知旧xy DiT及常见备份根目录在3090不存在。该结果只覆盖以上明确目录，不等于全挂载的唯一性证明。

清理代价是失去各自的中途恢复点。14个无独立评测/诊断引用的文件可保留为待授权处理候选。执行时仍须由主线程在4090重新核对路径、inode/link count、`.pt.done`、活动句柄及当前磁盘基线。本审计不授权或执行删除。

## 14个未发现独立引用的候选

两条run的 step 为 101k、102k、104k、105k、107k、108k、109k，各七个。

| Run family | step | bytes | `.pt.done` SHA256前缀 | 结果 |
|---|---:|---:|---|---|
| std_envelope | 101k | 1,851,288,700 | `ddc72539` | 未发现精确路径引用或独立诊断/评测文件 |
| std_envelope | 102k | 1,851,288,700 | `7a838a0d` | 未发现精确路径引用或独立诊断/评测文件 |
| std_envelope | 104k | 1,851,288,700 | `c85140ec` | 未发现精确路径引用或独立诊断/评测文件 |
| std_envelope | 105k | 1,851,288,700 | `843202fb` | 未发现精确路径引用或独立诊断/评测文件 |
| std_envelope | 107k | 1,851,288,700 | `c0bc9e04` | 未发现精确路径引用或独立诊断/评测文件 |
| std_envelope | 108k | 1,851,288,700 | `e770b578` | 未发现精确路径引用或独立诊断/评测文件 |
| std_envelope | 109k | 1,851,288,700 | `397a466d` | 未发现精确路径引用或独立诊断/评测文件 |
| std_envelope_pair | 101k | 1,851,288,892 | `15029d2d` | 未发现精确路径引用或独立诊断/评测文件 |
| std_envelope_pair | 102k | 1,851,288,892 | `fe8c19ad` | 未发现精确路径引用或独立诊断/评测文件 |
| std_envelope_pair | 104k | 1,851,288,892 | `751e37c8` | 未发现精确路径引用或独立诊断/评测文件 |
| std_envelope_pair | 105k | 1,851,288,892 | `5865fdf0` | 未发现精确路径引用或独立诊断/评测文件 |
| std_envelope_pair | 107k | 1,851,288,892 | `d79c60ac` | 未发现精确路径引用或独立诊断/评测文件 |
| std_envelope_pair | 108k | 1,851,288,892 | `122f0cc6` | 未发现精确路径引用或独立诊断/评测文件 |
| std_envelope_pair | 109k | 1,851,288,892 | `ff8ae152` | 未发现精确路径引用或独立诊断/评测文件 |

以上14个候选文件长度之和约25.92 GB十进制。`.pt.done` marker中的完整SHA、step、size与atomic状态保留在原路径。引用审计没有读取checkpoint权重内容。

## 保留项与实验闭环

| Run family | step | bytes | 状态和来源证据 | 决定 |
|---|---:|---:|---|---|
| std_envelope | 103k | 1,851,288,700 | marker SHA `7dfb0d53…`；`gpu_eval_103000/complete.json`绑定marker SHA，eval200 N=200，3090 GPU、EMA、Heun50、CFG1，固定原始CSV及噪声顺序 | 保留，完整已测轨迹节点 |
| std_envelope | 106k | 1,851,288,700 | marker SHA `6f7e1594…`；`diagnostics/0106000.json` 1,160 bytes，含该权重条件表征/梯度诊断数据 | **保留**，独立诊断的唯一模型依赖 |
| std_envelope | 110k | 1,851,288,700 | completion正常到110k；marker SHA `1d8d1530…`；`gpu_eval_110000/complete.json`绑定同SHA并完成eval200 N=200 | 保留，run终点与已评测节点 |
| std_envelope_pair | 103k | 1,851,288,892 | marker SHA `e4f136e1…`；`gpu_eval_103000/complete.json`绑定marker SHA，eval200 N=200，3090 GPU、EMA、Heun50、CFG1 | 保留，完整已测轨迹节点 |
| std_envelope_pair | 106k | 1,851,288,892 | marker SHA `6c670d2b…`；`diagnostics/0106000.json` 1,157 bytes，含该权重条件表征/梯度诊断数据 | **保留**，独立诊断的唯一模型依赖 |
| std_envelope_pair | 110k | 1,851,288,892 | completion正常到110k；marker SHA `f3a27082…`；`gpu_eval_110000/complete.json`绑定同SHA并完成eval200 N=200。pair110为当前4090在线checkpoint | 保留，服务依赖、run终点和已评测节点 |

两条run的 `train.jsonl` 均在候选各step有loss/grad运行日志。这个日志可保留运行轨迹，但不能替代权重、不能重建其EMA/optimizer状态，也不能提供该权重点的生成质量测量。两个106k诊断JSON可保留结论数值，但如果需要重新载入模型复算诊断，仍须保留对应checkpoint。

## 3090副本检查

在3090 `/root/Workspace/DiT` 与 `/root/Workspace/DiT-serving-S4` 两个已知S4根目录中，两个1205 run family目录不存在完整checkpoint集合。专用serving目录只复制了在线pair110@110k，不含上述16个节点。`/root/Workspace/xy/DiT`、`DiT-backup`、`DiT_backup`、`DiT-archive`与`DiT_archive`这些预期根均不存在。未知mount、对象存储及其他服务器没有被扫描，因此14个候选不能描述为已存在副本或完全可重建。

## 删除前复核步骤

1. 迁移及3090生成验收完成后，逐路径重新检查14个manifest候选的绝对路径、size、link count、marker和进程句柄。
2. 核对并保留两边106k诊断JSON、两边103/110 GPU eval completion/CSV/结果图、两个run completion/config/log/身份记录。
3. 对照其余主线和离线备份是否有用户希望保存的中途恢复状态。
4. 只有将候选状态明确更新为拟删除，并逐项记录最终处理批次后才执行删除。清理前后统计文件系统实测回收量。
