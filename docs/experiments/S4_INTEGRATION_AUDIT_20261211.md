# S4 Agile integration audit

**审计日期**：2026-12-11（CST）  
**工作树**：`G:\GitHub\DiT`  
**范围**：训练入口、配置与模型边界、数据装配、检查点/EMA、现有测试，以及本轮 S4 Agile 各阶段代码能否接入主链路。  
**审计性质**：只读。本文没有启动长训、修改现有训练代码、改动远程服务或写入训练资产。

## 结论

仓库有一条可以复用的 U-Net Flow Matching 主链路，但它不是方案里描述的“直接接上即可”的 G3 训练器。稳定的主入口是：

```text
python -m src.unet.train --config src/unet/configs/<run-config>.json
```

`src.unet.train` 将 JSON 构造成 `src.unet.io.Config`，由 `Config.validate()` 检查身份与预算，`build()` 创建 `LatentUNet`，然后把 `TrainState` 交给共享的 `src.train.trainer.training_loop`。已有 `tools/style_matrix/runtime/train.py` 是另一条研究矩阵入口，必须使用模块方式运行：

```text
python -m tools.style_matrix.runtime.train --spec <spec.json> --stop <step> --run <run-dir>
```

这两条入口的配置和检查点合同不同。把矩阵 spec 直接传给 U-Net 入口，或把 U-Net checkpoint 当作矩阵 checkpoint 续训，都会绕过已有的身份检查或直接失败。

本轮已有的复用点是：256px 图像对应 `[B,4,32,32]` latent、`[B,1,64,64]` STD 条件、BF16 autocast、channels-last 模型/latent、fused AdamW、严格配置校验、原子异步 checkpoint 和 EMA 配对更新。可直接接入的 S4 方案最小边界应是“独立 adapter/auxiliary objective + 矩阵 runner”，而不是把 G/T/B 路由塞进 `LatentUNet.forward()` 的现有 writer/style 参数中。

当前主要阻塞有四项：

1. 仓库原有主循环没有 `A_G/A_T/A_B` 三路适配器、时间窗锁定、高 `t` 两步回读或 C2 冻结分支的 startup hard assertions。
2. 原有 `CriticLoss` 是 latent 双头 writer/brush critic，依赖 `.npz` STD bank，不能当作计划中的物理阻断 C2。当前 `tools/c2_critic/model.py` 已有三分支 forward smoke 能力，但尚无接入 `training_loop` 的 objective/冻结 checkpoint/admission gate 合同。
3. 原有 `StdBank` 从 `torch.load(..., mmap=True)` 读取版本 2 variants 并在 batch 上做 CPU index；它不是 Sprint 1 要求的连续 int8 五通道 `np.memmap`，也没有自动坏图过滤和 `attrs.parquet` 合同。
4. 仓库的全局测试入口覆盖的是 `src.train.*` DiT 入口，尚未把新建的 geometry/Fsoft/C2/Field-FM/route 模块加入入口导入和 smoke 清单。当前能导入或完成 tensor backward，只能说明模块级可用，不能说明真实数据或主训练链路已接通。

## 已验证的主链路

### U-Net FM 入口

| 层次 | 文件 | 已验证合同 |
|---|---|---|
| CLI | `src/unet/train.py:18-59` | 必须有 `--config`；JSON 直接构造 `Config`；缺字段/非法组合由 `Config.validate()` 抛错；`style_matrix_repr>=0` 时拒绝使用该入口 |
| 配置 | `src/unet/io.py:14-215` | `objective='flow'`；三尺度 channels；batch、budget、interval 必须为正；`eval_every == ckpt_every`；channels-last 或 NCHW 显式选择 |
| 构模 | `src/unet/io.py:217-282` | `latent_cnn_unet_v1` 构造 `LatentUNet`；可选 writer FiLM、stage condition、reference、brush 和旧 style-matrix wrapper；条件表 shape 不匹配直接失败 |
| 模型 | `src/unet/model.py:9-238` | latent 必须是 `[B,4,32,32]`；STD 必须是 `[B,1,64,64]`；script 必填；U-Net 中层 attention 走 `F.scaled_dot_product_attention` |
| 训练状态 | `src/unet/train.py:255-272` | `TrainState` 交给 `src.train.trainer.training_loop`；模型可选择 `torch.compile`；共享 loader、EMA、checkpoint、inline eval |
| 评测/载入 | `src/unet/io.py:324-378` | checkpoint 需有已知 architecture；EMA/raw 严格载入；未知 DiT checkpoint 被拒绝 |

### 矩阵 runner

`tools/style_matrix/runtime/train.py` 采用独立 `spec['config']` 和 `spec['identity']` 合同。启动时会拒绝已有未显式续训的 run、检查 `.pt.done` 最新 checkpoint、验证 parent identity、恢复 RNG，并以 `OffsetSampler` 对齐 sampler epoch/offset。它已经支持：

- `kind == 'joint'` 的 EG/decoder auxiliary objective；
- perceptual objective；
- 本轮新加入的 `writer_style` auxiliary（当前工作树改动，尚未作为本审计的已验收结论）；
- `freeze_backbone` + `train_scope` 的参数冻结语义；
- 每步 FM、可选 pair loss、EMA、diagnostics 和异步原子 checkpoint。

因此，G3 的最小接入位置应优先评估这个 runner 的 `auxiliary`/`writer_auxiliary` 扩展点。真正接入前仍需增加一个独立的 route objective，使其显式保存 C2/Fsoft/VAE/尾步 fingerprint、adapter 参数名、预算和时间窗，而不能只复用 `writer_style` 字段名。

## 可复用接口与不匹配项

| 计划组件 | 当前可复用实现 | 已知不匹配或阻塞 | 最小接入动作 |
|---|---|---|---|
| Sprint 1 五通道缓存 | `src/unet/style/representations.py:8-73` 可从 STD 计算多尺度几何；`src/unet/velocity.py:30-49` 有运行时 geometry 派生 | 这些都在 GPU/运行时生成，未形成 `[I,S,U~,V~,D]@128²` int8 mmap、bitmap、属性与 source-group manifest | 使用独立 `tools/geometry_memmap` writer；将 metadata/shape/scale/zero-point 作为唯一 reader 合同，不能改名复用旧 `.npz` |
| Fsoft | 当前工作树有 `tools/fsoft_distill` 模块 | 现有主 loader 不认识新 cache；没有真实数据 admission panel 或固定 20k/全量微调状态 | 先以 cache reader 做独立 smoke，再在明确的 auxiliary/condition adapter 中接入；将 checkpoint marker 和 source CSV hash 写入 run manifest |
| C2 E_G | 当前工作树 `tools/c2_critic/model.py` 的 `GeometryBranch` 计算 `f_tgt-f_std` 与 `f_tgt*f_std` 后才进 head | 需要真实 target/std geometry、槽内 CE/rank、属性 Huber、冻结/梯度检查；旧 `src/loss/critic_loss.py` 不满足该结构 | 为 C2 建独立 train/evaluate 入口；训练完成且有 SHA/2AFC/字符探针后，才允许 G3 加载 |
| C2 E_T | `DirectionBranch` 接收 `[S,U~,V~]` 并返回 embedding/slot/attr | 尚无训练数据拆分和指标合同 | 复用 branch，不复用旧 critic checkpoint；补 slot/script mapping 与 2AFC 记录 |
| C2 E_B | `BrushBranch` 从方向/曲率中心生成 8 个 patch，`mean+std` 无序池化 | 当前模型 smoke 只证明 forward/backward；真实 patch 选点、图像极性和属性标签还未验收 | 固定 `patch_size`、方向桶和 curvature 算法进入 manifest；增加冻结参数 `grad is None` smoke |
| G3 三路 route | `src/unet/style/interface.py` 的 `MatrixUNet`、`src/unet/style/injections.py` 的 4 种 injection、`src/unet/velocity.py` 的 writer residual 可参考 | 没有三路命名/独立参数组/时间窗/两步回读/3% gradient budget；现有 `MatrixUNet` 的 `state` 是单一 representation | 新建独立 route wrapper 或 objective，保持 base `LatentUNet` state_dict strict-load；先做 zero-init `v_init-v_parent` parity，再接 aux backward |
| EMA | `src/train/ema.py:57-125` 缓存参数配对并用 `_foreach_mul_/_foreach_add_` | 方案文字要求 `_foreach_lerp_`，仓库现实现是等价的乘加批处理；改动属于全局行为，不应在本阶段顺手替换 | 先沿用已验证实现并在审计中标记；若后续要改，单独做 parity/benchmark，不与 G3 结构变更混合 |
| checkpoint | `src/train/ckpt.py:57-150` 临时文件、fsync、`os.replace`、SHA/size `.done`；`CheckpointManager` 是薄门面 | 现有 writer 默认按完整 checkpoint 文件命名，不自动只保留 `latest.pt`+里程碑；矩阵 runner 也保留每个 milestone | 在新 run root 里显式配置保留策略，不能改全局 prune 语义；任何 G3 checkpoint 必须同时保存 route/C2/Fsoft identity |
| Field-FM | 当前工作树 `tools/field_fm` 已有 F0/F1 config、memmap reader、FieldUNet、weighted/consistency loss | 不能把 smoke 或短跑当作 10K Go/No-Go；F1 的视觉比较、同 seed 和 VAE baseline 尚无证据 | 先运行 reader/model/loss smoke，再登记 bounded run；结果只写 measured/hypothesis/blocked 分类 |

## 测试与实测冒烟

### 现有回归测试

以下只读命令在本机通过，结果为 **34 passed, 4 warnings, 13.65s**：

```text
python -m pytest -q tests/test_entry_imports.py tests/test_sde_time_window.py \
  tests/test_infra_loop_state_init.py tests/test_critic_mapping.py \
  tests/test_crosschar_pilot_gate.py
```

覆盖内容包括：训练/评测入口导入、训练循环变量顶层初始化、SDE 时间窗边界、critic writer/script remap 和 cross-character pilot gate。它们没有覆盖本计划的新 cache、C2 loss、G3 route 或 Field-FM 长训。

### 模块导入与 C2 tensor smoke

```text
python -c "import importlib; mods=['src.unet.train','src.unet.io','src.unet.model','src.unet.style.interface','src.unet.style.injections','src.unet.velocity','tools.style_matrix.runtime.train','src.train.trainer','src.train.ema','src.train.ckpt','src.unet.data','tools.c2_critic.model','tools.writer_classifier.train']; [importlib.import_module(m) for m in mods]; print('imports_ok',len(mods))"
```

输出：`imports_ok 13`。

```text
python -c "import torch; from tools.c2_critic import C2Critic; m=C2Critic(num_slots=8,num_scripts=3); g=torch.rand(2,5,128,128); s=torch.rand(2,5,128,128); i=torch.rand(2,1,256,256); o=m(g,s,i); print({k:sorted(v) for k,v in o.items()}); loss=sum(x.float().mean() for branch in o.values() for x in branch.values()); loss.backward(); print('c2_backward_ok',sum(p.grad is not None for p in m.parameters()))"
```

输出：

```text
{'G': ['attr', 'embedding', 'slot_logits'], 'T': ['attr', 'embedding', 'slot_logits'], 'B': ['attr', 'embedding', 'slot_logits']}
c2_backward_ok 49
```

这证明当前 C2 模块在随机 tensor 上三分支可反传，不证明真实数据覆盖、训练收敛、2AFC 或字符泄露门通过。

### 入口帮助与硬件现场

```text
python -m src.unet.train --help
python -m tools.style_matrix.runtime.train --help
python -c "import torch; print({'torch':torch.__version__,'cuda_available':torch.cuda.is_available(),'cuda_device_count':torch.cuda.device_count()})"
```

本机输出为 PyTorch `2.13.0+cu132`、CUDA 可用、单卡可见。`src.unet.train --help` 与矩阵 runner help 均成功；这只是 CLI/import 证据，不能替代 3090 真实训练。

## 最小接入顺序

1. **先完成 cache contract**：用真实 CSV/图片构建 metadata、mmap、bitmap 和 attrs，验证行数、shape、dtype、拒绝原因、源身份和可恢复写入。Field-FM reader 应直接消费同一 metadata，不再有第二份 shape/scale 解释。
2. **独立验收 Fsoft 和 C2**：先做真实小批 forward/backward，再做固定 val 2AFC、E_B 字符探针、冻结参数梯度检查和 checkpoint SHA。未通过时 G3 启动必须失败。
3. **在矩阵 runner 外挂 route objective**：保持 parent U-Net 的 strict state_dict；route 只新增三路 adapter、C2/Fsoft handles、时间窗和 gradient budget。启动检查依次验证 parent identity、zero-init parity、冻结模块 no-grad、三路非零有限梯度。
4. **把观察证据接入 run state**：每 2,500 步记录固定 panel manifest、adapter RMS、`g_aux/g_base`、显存和吞吐。日志/诊断使用允许的边界同步，不能把每步 `.item()` 扩散到主模型 forward。
5. **最后才跑 Field-FM bounded spike**：F0/F1 共享 manifest、seed、预算和采样协议；Go/No-Go 面板必须独立于训练 loss 记录。没有 10K 证据时只写 validated/hypothesis。

### 本轮并行产物的 reader 交接缺口

本审计完成前再次静态核对新增模块，发现 geometry builder 与 Field-FM 已共享同一 metadata 合同，但 Fsoft/C2 仍有独立格式：

| producer/consumer | 当前输入/输出 | 交接状态 |
|---|---|---|
| `tools/geometry_memmap/build_memmap.py` | 写 `metadata.json`、`geom_128x5.mmap`、`std_geom_128x5.mmap`、`attrs.f32.npy`、`valid_bitmap.npy`、`manifest.parquet`；metadata 有 shape、scale、zero_point | producer 合同清楚，尚需真实全量构建和 source split 验证 |
| `tools/field_fm/data.py` | 直接读上述 metadata 和 mmap，按 bitmap 过滤无效行 | 与 producer 静态接口已对齐 |
| `tools/fsoft_distill/data.py` | 读 `targets.npy`、`manifest.json`、`valid_bitmap.npy`，并要求所有 bitmap 都为 true | 不能直接消费 geometry builder；既不能读取逐行就绪的有效子集，也不能按同一 row_id 流式扩展 |
| `tools/c2_critic/data.py` | 读 `torch.save` payload，包含 int8 `geom/std_geom`、256² image、writer/script/character/source-group、attrs 和 slot_mask | 尚无从 metadata/mmap 到该 payload 的 adapter；一次性全量 tensor payload 还会重复缓存占用 |

还存在 Fhard 单源缺口：`tools/fsoft_distill/hard_target.py` 的 `extract_fhard()` 使用硬 skeleton、无 `K` 权重的 `U/V` 和按图像尺寸归一的 `D`；`tools/geometry_memmap/fields.py` 的 `build_fields()` 使用软 skeleton、structure-tensor coherence 权重和独立 SDF 归一。两者不能未经数值合同对齐就共同被称为计划中的 `[I,S,U~,V~,D]`。集成时应让 Fsoft 直接蒸馏同一 geometry producer 的字段，并保留原 row_id、bitmap 和量化解码公式。

这些是静态接口缺口，已通知编排器；本文未修改 worker 代码，也未将这些组件标记为端到端通过。

## 不应直接做的接入方式

- 不要把五通道 geometry 伪装成 `std_soft` 一通道输入。`LatentUNet.forward()` 已严格要求 `[B,1,64,64]`，这会破坏旧 checkpoint 和 STD 语义。
- 不要把旧 `CriticLoss` checkpoint 改名为 C2。旧 critic 的输入、STD bank、head 和标签合同不同。
- 不要把 `MatrixUNet` 的单一 `style_representation` 直接称作 G/T/B 三路；它没有三路时间窗和独立梯度预算。
- 不要在 `src/train/trainer.py` 里复制一份新的训练循环。该文件已约 1000 行，并承担既有 DiT 训练状态机；新增路线应通过已有 runner 的小接口或独立模块接入。
- 不要用“进程仍在”“GPU 空闲”“文件存在”作为阶段完成证据。必须有可加载 artifact、命令输出、身份记录和对应指标。

## 阶段状态建议

截至本审计，建议状态为：

| 阶段 | 建议状态 | 依据 |
|---|---|---|
| Day 0 | `validated`（代码边界）/ `blocked`（3090 长训放行） | 本地入口、检查点/EMA 机制清楚；3090 服务保护、父点和运行根仍需现场复核 |
| Sprint 1 | `active` | 新 cache/Fsoft 模块正在形成；尚无真实全量 mmap 和视觉 admission panel |
| Sprint 2 | `validated`（module smoke）/ `active`（训练验收） | C2 三分支 tensor backward 已通过；尚无真实 2AFC、字符探针和冻结 SHA |
| Sprint 3 | `planned` | 现有 style/velocity 仅为参考，三路 route/hard assertions/回读未形成可验收合同 |
| Sprint 4 | `validated`（代码 smoke）/ `planned`（bounded run） | F0/F1 reader/model/loss 代码已出现，尚无同协议 10K 对照结果 |

本表是接口审计结论，不是对其他 worker 未提交改动的验收。阶段转移应由编排器在读取 artifact、state 和 smoke 输出后执行。

## 2026-12-11 后续几何/Fsoft 交叉审阅

在数据/Fsoft workers 修复 reader 后，独立复跑以下检查：

```text
python -m tools.geometry_memmap.smoke
python -m tools.fsoft_distill.integration_smoke
python -m tools.field_fm.smoke
```

缓存 builder 冒烟通过，覆盖 `stop_after=1` 后用同一 manifest 续建；Fsoft 合成链路从 builder、bitmap reader、CUDA 训练一步走到原子 `latest.pt`；F0/F1 也各完成一次 CUDA smoke。以上是可执行性证据，数据均为临时合成样本，不代表 3090 全量数据训练。

### 通道数值合同

我用确定性、方向已知的 128² 黑笔画检查了当前字段。`load_gray` 的张量口径是白底 1、黑墨 0，`I=1-gray`，二值 ink mask 用 `gray<0.5`；距离场 `D=EDT(~ink)-EDT(ink)`，因此墨内负、背景正。F1 配置使用 `sdf_ink_sign=-1`，该符号相符。原 STD 条件库 `std_bbox64` 是黑底白字，`tools/agile_runtime/prepare_rows.py` 检查后显式反相并缩放为白底黑字，方向和极性合同一致。

轴向检查中，粗水平/竖直笔画分别得到 `U≈+0.79/V≈0` 和 `U≈-0.80/V≈0`，与当前 `x` 向右、`y` 向下、无向切线双角约定一致。但把同一笔画旋转到 ±45° 后，`median hypot(U,V)` 都是 **0.000**，其他 15° 网格方向约为 0.65–0.89。原因是当前方向由局部灰度梯度计算，在笔画中心线梯度退化处，恰好 ±45° 的 U/V 场会消失。C2 的 `E_T` 与 F1 都会直接消费这两个通道，所以几何 cache 虽然完成 shape/reader smoke，方向场尚未通过科学验收，不能开全量 ETL 或据此训练 C2/F1。建议用 structure tensor 的主特征方向导出切线双角方向，再以水平、竖直、±45° 和每 15° 的方向扫描验证字段模长和角度。

历史 `is_inverted` 字段是上游曾否反转的来源记录，不等于当前图像仍待反转。本地已清洗 `assets/new8_20261115/train.csv` 共 16,228 行，例 `img_id=381245` 的标记为 `1`，但当前文件四角中位灰度约 202、暗像素约 9.7%，已经是白底黑墨；对这张图再按历史标记反转会造成监督错配。Cache producer 应只接受明示针对当前 `image_path` 的翻转字段，实际训练准备脚本目前不输出该字段时默认不翻转，并把历史标记单独保留为 provenance。另一个高墨样本 `img_id=204929` 四角为白而暗像素约 67.7%，当前被记录为 `ambiguous_polarity_or_solid` 并隔离，不能仅凭四角猜测并自动反相。

stroke-width 属性已按 128px 缓存换算成像素单位并写入 metadata。8 邻域 crossing number 已替换旧的普通邻居计数，确定性拓扑 fixture 通过：水平线 `(2 endpoints, 0 junctions)`、折角 L `(2,0)`、T `(3,1)`、X `(4,1)`。实现和 fixture 在提交 `246e0b83`，`python -m tools.geometry_memmap.smoke`、`ruff check tools/geometry_memmap/fields.py tools/geometry_memmap/smoke.py` 均通过。

剩余验证限制：拓扑 fixture 是细化后的合成像素画；目标作者样本的 crossing number 分布、8 邻域端点与交点在草书自交处的含义仍需 9 槽真实面板核验。Fsoft integration smoke 也尚未覆盖历史反转标记样本，因此其 reader 是否使用 manifest 显式 invert flag 必须在真实训练前核对，确保 input grayscale 与 producer target 使用同一 polarity。

