# MOSS-Calli 300M：允许轻量训练的文字能力保留剪枝方案（V2）

**日期：2026-11-16｜修订范围：剪枝阶段与 Top8 数据协议｜主线仍为 MOSS-Image-Base → 300M → S4 50k**

## 0. 结论及与 V1 的变化

**建议将纯权重剪枝升级为「冻结 5B + 有限可训练结构掩码 + 300M 可恢复性验证」。**

核心目的不是让 5B 学会书法，而是在不修改原权重的情况下，利用真实书法图像及标准字形，找到更适合最终书法训练的保留层、残差坐标、Attention Head 和 FFN 神经元。

**严格边界**：

- 原始 MOSS-Image-Base 权重 `W0` **只读、全程 `requires_grad=False`**；无 5B 全参数优化器、无 5B LoRA、无 5B 权重合并。
- **不加载 Qwen Text Encoder，不缓存文本 embedding**；MOSS Text Adapter 从训练图和最终模型中删除。
- 裁剪阶段允许训练 **mask logits** 和一套临时/可迁移的轻量字形接口（下文 P1），而不是训练 5B 主干。
- 物理裁剪**一次性生成** 30 层、896 hidden、7 heads、2432 FFN 的约 300M 小模型；**没有 1B/691M 中间模型**。
- 只在约 300M 小模型上做正常全参数更新；最后使用已经核实的 **S4@50k 配方**，总计 50,000 次小模型更新（含候选验证阶段的更新）。
- 原始 MOSS 文本理解和文本渲染机制依赖联合图文 attention。**删掉 TE 后不能保证保留原版文本到文字的对齐能力**；本任务保留的是可迁移的**汉字视觉结构生成能力**，并用 `std-soft g` 显式指定所写字符。

### 为什么需要更改

纯权重 `||W||` 排序无法判断哪些通道在真实汉字笔画上起作用。SANA-1.5 用 Block Importance 做深度裁剪；TinyFusion 进一步强调：**剪枝瞬间损失小，不等于训练后可恢复性好**。OBS-Diff 提供扩散时间相关、成组结构选择的依据；PPCL 强调深宽的联合压缩。不过它们的原始实验都不能直接证明 **5B→300M、删除文本条件** 后仍保有文字能力。本文采用适合本任务的有限训练方案，而不是照搬论文的质量数字。[R2–R5]

## 1. 模型及精准目标

| 参数 | 原始主干 | 目标主干 |
|---|---:|---:|
| Transformer blocks | 42 | **30** |
| Residual dimension | 3072 | **896** |
| Attention heads | 24 | **7** |
| Head dimension | 128 | **128（完整保留）** |
| FFN intermediate | 8192 | **2432** |
| 输入/输出图像通道 | 128 / 128 | **128 / 128** |
| 文字相关模块 | Text Encoder + Adapter | **0** |

目标主干约 **300M** 参数（不包括 Glyph/S4 条件及 FLUX.2 VAE）。FLUX.2 VAE 固定，256×256 图像打包后为 `[B,128,16,16]`，共 256 个图像 token。

结构化索引：

- `L`：保留 30 个原始 Block ID；
- `I`：所有保留层**共享**的 896 个 residual channel ID；
- `H_l`：每个保留层独立的 7 个完整 128D attention head ID；
- `J_l`：每个保留层独立的 2432 个 FFN neuron ID，up/gate/down 成组一致。

四种索引之间不可混淆；Head 的 128D 坐标不等于 Residual 的 `I`。

## 2. 总流程（没有额外大模型训练支线）

```text
官方 MOSS-Image-Base 5B（W0 永久只读）
                  │
                  ├─ A. 原权重协同能量评分 → 静态 mask 基线
                  │
                  ├─ B. 冻结 5B 前向，真实 latent 激活校准 → 激活感知 mask
                  │
                  └─ C. 冻结 5B 权重；只训练 mask logits + 小 Glyph Bridge
                           128 steps 接口预热 + 512 steps 掩码优化
                                    │
                         得到任务驱动 mask
                                    │
                  ┌─────────────────┴─────────────────┐
                  ▼                                   ▼
           全部方案一次性物理切片，得到等形状 300M 候选
                                    │
                          相同 S4 配方各训练 5k
                                    │
                     留出集比较字形正确/拓扑/书家
                                    │
                      固定规则选定主线并续训至 50k
                                    │
                        最终 300M S4 书法模型
```

这里 **A/B/C 是三种同规模剪枝索引候选**，不是依次训练 5B、1B、300M。只有 C 阶段在 5B 计算图上进行轻量掩码优化；原始 5B 的任何权重均保持不变。

## 3. P0：数据及冻结 5B 前向校准

### 3.1 样本协议

按用户 2026-11-16 更正，只使用**当前 Top8 训练 CSV `assets/new8_20261115/train.csv`**及其真实原始图像，不加入全部 39 万张书法数据。当前 CSV 共 16,228 行、8 位书家、楷/行/草 3 个书体；Writer 使用当前连续 0..7 映射，不继承旧 S4 的 Top10 ID 语义。预留互不重叠的 `prune_train` / `prune_valid`；`val100` 和最终测试不参与掩码优化或候选选择。

使用冻结 FLUX.2 VAE 重编码相同 PNG，执行 **2×2 pack → 128 通道 BN 标准化**；不使用 SD-VAE 4 通道缓存或 `0.18215` 缩放因子。

为了让掩码识别结构而非仅识别墨量，校准样本按 Writer、Script、笔画复杂度、墨量、洞/近邻笔画、Noise timestep 分层。建议：`prune_train=4096`，`prune_valid=1024` 个真实样本（从原训练数据中划分，不占用测试集）。

### 3.2 5B 图像独立前向

原版 MOSS 代码要求至少一个文本 token。不能简单传空的 `context` 到现有 `forward`；应实现独立的 **image-only forward**：仅 video_embedder、图像 RoPE、时间调制、42 个 block 与速度预测头，**不实例化 Text Adapter 和 TE**。

这是一个**改变了原始输入分布**的函数。只用它分析生成主干的响应和激活，不把 image-only 5B 的输出当成可靠书法教师，也不强迫小模型长期拟合其 velocity。

在 `torch.no_grad()` + BF16 下分批收集：

- 各 block 输入/输出 residual 的 RMS、余弦、位移范数；
- Attention 各 Head 经输出投影与时间 gate 之后的贡献 RMS；
- SiTU-GLU 各 FFN neuron 的激活波动、经 down projection 的输出贡献；
- 每个 residual channel 在图像输入、时序调制、各 block 和最终输出中的活跃度；
- 时间区间（高/中/低噪声）分别汇总，而不是只统计单一 `t`。

仅保存聚合的 FP32/FP64 统计，不缓存 42×3072 的全部样本激活。

### 3.3 三类候选的作用

| 掩码 | 打分依据 | 目的 |
|---|---|---|
| A：Weight-Coop | 归一化联合权重能量 | 不依赖分布的可复现基线 |
| B：Activation-Coop | 权重 + 真实 calligraphy latent 的激活/贡献 | 避免纯权重尺度伪重要性 |
| C：Learned-Mask | 真实 GT-FM 监督下学习结构 logits | 让保留结构直接受任务目标约束 |

A/B/C 固定 **完全相同的目标形状**。是否 C 更好，只能由后续等预算 300M 试训判定。

## 4. P1：冻结 5B 的可训练掩码（本次新增）

### 4.1 仅可训练哪些参数

**训练对象：**

1. 42 个 block gate logits；
2. 3072 个**全局共享** residual channel logits；
3. 42×24 个 attention head logits；
4. 42×8192 个 FFN neuron logits；
5. 轻量 Glyph CNN 与 `Glyph→3072` 内容 bridge。**它仅在掩码搜索时提供真实字形梯度，最后丢弃，不迁移为正式 S4 权重。**

结构 logits 合计 **348,186 个标量**；加上 Glyph Bridge，训练参数仍为少量新增参数。**没有任何 LoRA、没有训练 MOSS 原始 Q/K/V/FFN/时间层**。

为训练计算任务条件的梯度，5B 必须执行 forward/backward，但原始矩阵永远不计算、存储或更新 `.grad`。使用 checkpointing 降低激活显存；这一阶段是**轻量参数训练但不一定轻量算力**。

### 4.2 明确的训练过程

- **前 128 个 optimizer updates**：保留全部结构，仅训练 Glyph Bridge，使完整冻结主干开始接收标准字形信号。
- **后 512 updates**：冻结所有 MOSS 原始权重，训练结构 mask logits + Glyph Bridge。逐渐将 soft mask 降到**精确目标基数**：30 层、896 hidden、每保留层 7 heads、2432 FFN。
- 建议 `effective_batch=8`、microbatch 1、BF16、梯度累积；这些是剪枝搜索设置，**不是** S4 正式训练配方。采用固定 seed 和固定训练集窗口，记录全部实际步数。
- 优化目标使用与 S4 同定义的 GT Flow Matching，且只在真实书法图像 latent 上计算：

\[
\mathcal L_{\mathrm{mask}}=\mathbb E\bigl\|v_{W_0,\,m,\,G}(z_t,1000t,g)- (\epsilon-z_0)\bigr\|_2^2.
\]

其中 `W0` 始终冻结；`G` 是临时 Glyph Bridge，`m` 是可学习结构掩码。Writer 与 Script 的 R2/I1 仍留在最终 300M S4 阶段，不为这 640 步引入额外 Writer 分支。

**掩码选择算法：**可以使用 TinyFusion 风格的局部 mask 采样/STE、或预算固定的 hard top-k + straight-through。推荐每个局部区间使用可学习组合选择，避免 42 个独立 block gate 在全局组合上剧烈震荡。最终必须输出固定二值索引 `L/I/H_l/J_l`；推理模型**不保留任何 mask 计算**。

**不可做的事：**将这一阶段改成“先训练 MOSS 5B 若干步”、对 5B 使用 AdamW、引入未声明的 LoRA，或将临时 bridge 的训练统计伪装成原模型文本能力。

### 4.3 必须解决的模型等价问题

普通在 3072D 模型中把未选通道置零，**通常不等于**对矩阵物理切片得到的 896D 模型：

1. `RMSNorm` 的分母会计入被清零的通道，改变尺度；
2. 时间 embedding 中间层、shared modulation 的六组输出、最终 head modulation 的两组输出也必须使用同一 `I`；
3. 注意力门控必须落在原始每个完整 128D Head 的输出，再经 `W_o`；
4. FFN mask 落在成对 SiTU `up/gate` 之后、`W_down` 之前；
5. 每个残差块输出都必须维持未选 residual channels 为零；
6. 不保留的 block 必须变成严格 identity，而不是“乘了一个很小值”。

对二值 `I` 应采用 **mask-aware RMSNorm**：

\[
\operatorname{RMS}_{I}(x)=\sqrt{\frac{\sum_i m_i x_i^2}{\sum_i m_i}+\varepsilon}.
\]

在完全相同的强制索引下，`masked-5B image-only` 与物理裁剪后的 `300M image-only` 对应输出应数值一致（只允许浮点舍入误差）。**未通过这一检查，则该 mask 训练不能用于指导实际切片。**

尤其要验证 `time_embedding.0/.2`、`shared_block_modulation`、`final_norm_video` 以及 `final_linear_video`，而不仅是每个 block 的 Q/K/V/FFN。

### 4.4 掩码优化不等于真正的文字能力保证

即使有 Glyph Bridge，短暂训练后的冻结 5B 仍与原始联合图文生成模型存在分布失配。掩码训练只能得到一种**带任务标签的结构选择代理**；在极端压缩比下，可能倾向于对短期损失有利、却难以长期恢复的结构。

因此 C **必须与 A/B 同等预算比较**；不预设“mask 训练一定胜过权重/激活裁剪”。这也是 TinyFusion 强调 recoverability 而非初始损失的原因。[R3]

## 5. P2：权重物理切片及可继承性

将 A/B/C 三个掩码分别直接用于**原始未修改**的 MOSS-Base `W0`。**全部候选都丢弃 P1 临时 Glyph Bridge，并以相同随机种子、相同 S4 条件模块初始化开始小模型训练。**因此三个 300M 候选只有保留的原始 MOSS 子权重不同，不混入临时 Bridge 预训练的优势。

| 模块 | 继承规则 |
|---|---|
| `video_embedder.weight` | `W[I, :]` |
| `video_embedder.bias` | `b[I]` |
| `time_embedding.0.weight` | `W[I, :]` |
| `time_embedding.2.weight` | `W[I][:, I]` |
| `shared_block_modulation.weight` | `W[concat(k·3072+I, k=0..5)][:, I]` |
| `video_head_modulation.weight` | `W[concat(k·3072+I, k=0..1)][:, I]` |
| `layers[L[l]].q/k/v.weight` | `W[A_l][:,I]`，`A_l` 为保留 head 展开后的 128D 输出行 |
| `layers[L[l]].o.weight` | `W[I][:,A_l]` |
| `layers[L[l]].ffn_up_gate.weight` | `W[concat(J_l,8192+J_l)][:,I]` |
| `layers[L[l]].ffn_down.weight` | `W[I][:,J_l]` |
| `RMSNorm` | 按 `I` 保留 scale；Q/K 每个完整 head 保留原128D scale |
| `final_linear_video.weight` | `W[:,I]` |
| `text_embedder.*` | 完全删除 |

所有 bias/时间向量/Norm 的关联索引同理。新生成 dense 300M checkpoint 必须 `strict=True` 加载，并与掩码计算图进行逐条件前向一致性检查。

**不允许以“权重形状对了”代替继承证明**：输出逐张量原始 `source_sha256`、旧索引和新 tensor 哈希；报告原始权重没有任何数值改变。

## 6. P3：用少量真正的小模型训练评估“可恢复性”

这一步比直接比较刚裁下来的 FM Loss 更重要，也是当前最值得投入的附加训练预算。

对 A/B/C 三个**相同 300M 架构**：

1. 加上完整 S4 `R2 Writer×LocalCNN + I1 Spatial AdaGN`、Script 条件；
2. 使用当前 Top8 训练数据、原 S4 strong STD 日程、配对采样、条件 Dropout；当前 Top8 scratch 配置的 `std_shape_aug=off` 不覆盖本方案的 S4 strong STD 要求。
3. 每个候选固定训练 **5,000 次 optimizer updates**，effective batch 512；
4. 三者全部运行相同的**总 50k horizon**学习率：统一 `6e-5`、warmup1500、Cosine、WD0.02、EMA0.999/step；
5. 用**独立 prune_valid**比较 OCR 字形正确率、Ink-IoU/Skel-F1、笔宽、Writer 保真、LPIPS，同时记录训练 FM 曲线与吞吐。不给单一指标发明绝对成功阈值；完整报告 Pareto 关系。

选择一组后，**直接恢复它的 5k checkpoint，继续训练到 50k**，而不是重置为零再训练 50k。故所选模型的正式训练曝光**恰好为 50k×512**，与原 S4 配方相同；A/B/C 的 5k 搜索是额外实验预算，不作为 5B 的训练。

候选排序优先考虑**文字正确/笔画结构的共同表现**，同时报告 Writer 和感知质量，不将一项 OCR 增益自动等同于整体质量提升。原 `val100`、独立最终测试集均不得作为挑选 mask 的开发集。

**为什么不默认让所有方案完成 50k？** 这会把剪枝超参数搜索变成三倍正式训练开销。本次已经允许一定训练，5k 真实可恢复性试训比仅靠 mask energy 排名更贴近用户目标；如果预算允许，完整 50k 的静态 A 对照具有额外科研价值，但它不是主流程依赖。

## 7. S4 严格训练配置（选中 300M 后不再改）

真正产生 S4@50k 的冷启动配置来自仓库 `tools/style_matrix/prepare/cold_start.py`，**不是**后期不同初始化的 `prepare/specs.py`。

| 配置 | 原 S4@50k |
|---|---|
| Model condition | `STD + Writer-ID + Script-ID` |
| Style | `R2/I1` |
| Train CSV | `assets/new8_20261115/train.csv`（Top8，2026-11-16 更正） |
| Updates | 50,000（含候选5k） |
| Effective batch | 512 |
| LR | **所有参数统一 `6e-5`** |
| Weight decay | **0.02** |
| Warmup | **1,500** |
| LR | Cosine，`min_lr_ratio=0.1` |
| EMA | **每步 `0.999`** |
| Precision / compile | BF16 / `torch.compile` |
| Gradient clip | 1.0 |
| Loss | **仅普通 Flow Matching** |
| Time sampling | `sigmoid(N(0,1))`；模型时间 `1000×t` |
| Same-character paired sampling | **0.30**，仅改采样，不附加 Pair Loss |
| STD | `strong`，原离线 bank 与日程 |
| Condition drop | `all=.05, writer=.08, script=.08`；STD 永不 dropout |
| Eval | Heun 50 steps / 100 NFE；`shift=1`，Writer CFG=1 |
| Save / eval | 每 5k 更新 |

**同字配对只控制样本索引**，不能擅自令两张图共享噪声、FM 时间或 STD 增强。原 S4 的独立条件 Dropout 顺序、global batch 先采样后 microbatch 累积、EMA/optimizer/RNG 恢复规则全部照搬。

## 8. 工程风险与 48GB 实现

- **5B 掩码阶段**：BF16 冻结原权重约9GiB，但反向必须穿过冻结矩阵以更新 mask logits。使用 microbatch 1、激活 checkpoint、SDPA，不创建原始 5B 的 Adam 状态；先做 10 个真实更新的峰值显存与耗时验收。
- **Mask forward 不等于 dense pruning**：必须实现并检查 mask-aware RMSNorm；训练期间 soft mask 不是硬裁后的函数，最终硬 mask 的数值等价验证不可省略。
- **临时 Glyph Bridge 的去留**：仅用于 P1 掩码学习，裁剪后全部候选均丢弃它，统一重新初始化正式 S4 内容与 R2/I1 条件模块。由此不把 Bridge 预训练收益误归因为剪枝方法。
- **严谨对照**：A/B/C 在 300M 上共用相同 S4 条件初始化、训练样本与噪声种子。C 的 mask 虽经 P1 的临时字形接口优化，但正式 300M 不继承该接口；最终差异可主要归因于所保留的 MOSS 子权重。
- **候选小模型阶段**：Effective Batch=512，可通过 microbatch + accumulation 实现；`per_sample_loss.sum()/512`；一次全 batch 只执行一次 clip、optimizer、scheduler、EMA。
- **数据隔离**：prune_train/valid 不应触及正式 heldout/test；hash 全部 CSV、样本索引、latent、shape bank、MOSS 源权重、剪枝 mask 和代码版本。
- **断点恢复**：保存原始 raw、EMA、optimizer、scheduler、全 RNG、batch采样游标和 step；绝不默默重新 warmup 或从 EMA 恢复到旧 raw optimizer 状态。
- **禁止静默失败**：首步检验 `all(p.grad is None for p in MOSS_W0)`；同时验证每一种 mask logits、Glyph Bridge、S4 R2/I1 在预期阶段确实有非零有效梯度。

## 9. 必需验收与交付

在启动正式 50k 前，必须提交：

1. 原始 5B 权重源文件及 SHA256，证明训练后字节和权重张量完全未改变。
2. A/B/C 的 `L/I/H/J`、logits、排序依据及每阶段固定 budget；无 LoRA 参数和中间规模 checkpoint。
3. Masked-5B 与物理 300M 的二值 mask 前向一致性报告（覆盖 RoPE、RMSNorm、time modulation、Attention/FFN、final head）。
4. C 的 640 步可训练参数列表、梯度日志、max allocated/reserved、真实 step/s。
5. A/B/C 各 5k 的训练日志及完全相同条件的 `prune_valid` 内容/书家/结构/感知评价。
6. 选中模型继续到 50k 的 raw+EMA、固定协议全量评价、端到端速度及 VAE/DiT 分时。

## 10. 研究上必须诚实的界限

**不能宣称训练 mask 一定能“最大化保存”原 MOSS 的中文文字能力。** 该能力原本依赖图文联合注意力与文本编码器；在我们最终的视觉字形条件任务里，真正相关的是单字字符形态、局部笔画、字形结构和书家忠实度。

允许轻量训练的意义是：**用 GT Flow Matching 的真实任务损失学习结构选择，再用相同 300M 小模型的早期可恢复性评估确认选择**。这是比纯权重范数更有研究依据、也符合“5B 原权重绝不训练”的方案。

若最终 C 未超越 A/B，应照实记录结论；不强行把额外训练投入解释为必然有效。

---

## 主要研究依据

- [R1] [OpenMOSS/MOSS-Image 官方源码](https://github.com/OpenMOSS/MOSS-Image/blob/main/comfyui/moss-image/model.py)：42×3072、24 heads、8192 FFN；文本 token 与图像 token 在单流 attention 中联合计算。
- [R2] [SANA 1.5，ICML 2025](https://proceedings.mlr.press/v267/xie25b.html)：基于 Block Importance 的深度裁剪与短期恢复。
- [R3] [TinyFusion，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Fang_TinyFusion_Diffusion_Transformers_Learned_Shallow_CVPR_2025_paper.html)：可学习 mask 与剪枝后可恢复性；原论文使用 LoRA 模拟可恢复性，本文**不引入 LoRA**，而是使用有限训练的结构 mask 与等形状小模型试训。
- [R4] [OBS-Diff，ICLR 2026](https://arxiv.org/abs/2510.06751)：扩散时间感知的结构化裁剪与误差控制。
- [R5] [PPCL，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Ma_Pluggable_Pruning_with_Contiguous_Layer_Distillation_for_Diffusion_Transformers_CVPR_2026_paper.html)：深宽联合与连续块重要性。
- [R6] [Minitron，NeurIPS 2024](https://arxiv.org/abs/2407.14679)：独立处理层、head、FFN、hidden 的缩放与恢复。
- [R7] [FLAP，AAAI 2024](https://ojs.aaai.org/index.php/AAAI/article/view/28960)：激活分布统计、成组裁剪与补偿。
- [R8] [KiritoFD/DiT S4@50k 冷启动配置](https://github.com/KiritoFD/DiT/blob/main/tools/style_matrix/prepare/cold_start.py)；[训练器](https://github.com/KiritoFD/DiT/blob/main/tools/style_matrix/runtime/train.py)；[S4 条件模块](https://github.com/KiritoFD/DiT/tree/main/src/unet/style)。


## 11. 2026-11-16 执行记录与数据更正

- 执行机器：SSH `96`，项目 `/root/Workspace/xy/DiT`，使用空闲物理 GPU 1；GPU 0 的 Top8 scratch 训练不变。
- 当前 Top8 CSV：`assets/new8_20261115/train.csv`，SHA256 `b06718964c3edfef0fac16a8026e40915f54ac5e61910b093a726cb46a968d45`；8 位书家，3 个书体，16,228 行。
- 字形来源：`assets/new8_20261115/std_bbox64`；剪枝阶段读取该离线字形并使用 sigma=0.65 的 soft glyph。正式 S4 仍要求 strong STD，不能把现有 scratch 的 off 配置直接当成正式配方。
- 数据划分：逐图像像素 SHA256 去重，排除 `assets/new8_20261115/eval/*.csv` 的图像；按 Writer、Script、边界/墨量复杂度、墨量及洞数分层，4096 prune_train / 1024 prune_valid。重新用 FLUX.2 VAE 编码选中原图，不使用旧 SD latent 或全量 39 万训练窗口。
- 新入口：`python -m tools.moss_calli.prune_v2.run --out assets/moss_prune_v2_20261116`。A/B/C 都直接从原始 W0 切到 30/896/7/2432；旧 `train_p0.py` 的 LoRA 路线不用于 V2。
- 深度选择固定为六个连续七层局部组，各保留五层，A/B/C 使用同一局部预算。B 使用固定 192 个 prune_train 校准样本，按低/中/高噪声循环汇总；不把 192 校准样本表述为完整 4096 校准。
- P1 前128步预热临时 Glyph Bridge，后512步训练 mask+bridge；mask 在后384步降到精确基数，最后128步固定目标基数继续优化。有效 batch=8；首轮 microbatch=1 验证显存后，最终执行使用 microbatch=8，提高 GPU 利用率；每个样本的噪声与时间仍独立。
- P2 产物仅为未恢复的 image-only 候选。必须完成 P3 三个候选各5k的等预算 S4 恢复评价后才能决定主线；P2 完成不等于最终书法模型完成。

- 实读更正：Top8 旧 summary/spec 记载 16,428 行及旧哈希，当前 train.csv 实读为 16,228 行（不含表头）；本次 data_manifest.json 是当前数据的权威记录。排除已有评价图像并按像素去重后可用 15,407 张。


### 硬掩码数值契约修正

零填充的大 BF16 GEMM 与切片后的小 BF16 GEMM 即使数学等价，也可能因收缩维度改变而严重放大舍入误差。初次 B 检查 FP64 误差约 1e-11，但 BF16 相对误差最高约 64%，因此该检查不作为最终验收；首轮 C 在244步后中止，日志、optimizer及代码快照保留在 `rejected_zero_filled/`，不继承其参数。

最终硬前向直接从只读 W0 提取当前选中子矩阵，以与物理 dense 模型相同的 GEMM 形状计算。搜索的反向采用完整冻结掩码图作为 output straight-through surrogate：`canonical.detach() + surrogate - surrogate.detach()`（实现中先计算括号差以保证零值严格成立）。这是有偏的 STE 梯度估计，不把它表述为 hard top-k 的精确导数。最终 A/B/C 验收必须同时满足 BF16 对应输出完全一致，以及 FP32/FP64 数值检查；不再以单独 FP64 数学等价替代 BF16 验收。

最终 C 从相同 seed 重新开始完整128+512步，不使用被拒绝轮次的 Bridge、logits 或 optimizer。正式 S4 候选初始化仍全部丢弃临时 Bridge。

### P0–P2 最终完成记录

2026-11-16 已在96物理GPU1完成A/B/C三个直接剪枝候选，每个300,210,688参数。最终C完整完成128+512=640步，四类mask及Bridge梯度有效、原5B始终无梯度。A/B/C在三个时间点的BF16、FP32、FP64硬前向均逐元素一致（最大差异0），各312个继承源张量和切片张量的SHA256核对通过，原始源文件前后哈希一致。

最终P1每次有效更新平均0.912秒，峰值allocated约10.941GiB、reserved约12.102GiB。当前Top8数据实读16,228行，最终有效训练池4096、开发验证集1024。被拒绝首轮244步另行保留，不计入最终640步，也不向最终候选继承参数。

产物：`96:/root/Workspace/xy/DiT/assets/moss_prune_v2_20261116/{A,B,C}/dense.pt`。详见 [剪枝实测结果](MOSS_CALLI_PRUNING_V2_RESULT.md)。当前完成剪枝P0–P2，P3的三个候选各5k恢复评价及最终50k尚未启动，未根据剪枝损失擅自选择主线。
