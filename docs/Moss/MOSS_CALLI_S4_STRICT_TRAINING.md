# MOSS-Calli 300M｜严格 S4 配方训练实施规范

**版本：2026-11-15 · 主线锁定版**

## 0. 目标及禁止事项

从**未经修改、未经训练的 MOSS-Image-Base 预训练权重**中，一次性结构化裁剪出约 300M 的图像 Transformer，接入 S4 的 `STD + Writer-ID + Script-ID` 条件体系，再按已验证的 **S4@50k 冷启动配方**训练整个小模型。

```text
MOSS-Image-Base（原始 5B 权重，只在 CPU 读取）
    └── 删除 Text Encoder / Text Adapter
         └── 一次性 42层×3072 → 30层×896 的权重切片
              └── ~301M 主干 + S4 R2/I1 条件模块
                   └── 50k optimizer updates，直接全参数 Flow Matching
                        └── EMA checkpoint → 冻结 FLUX.2 VAE 解码
```

**禁止：**5B forward/backward、5B LoRA、5B 条件预热、梯度校准、教师响应缓存、中间 1B/691M 训练、KD loss、GAN、REPA、Critic、Pair Ranking Loss、训练 VAE。没有隐藏的教师或中间阶段。

严格说这叫**预训练权重继承 + 剪枝后迁移训练**，而非响应型知识蒸馏；不以术语混淆技术路线。不能数学保证剪枝后优于随机初始化，必须通过匹配对照检验。

## 1. 审计结论：到底什么是 S4 配方

仓库存在**两个不同年代的同名 S4 计划**。本次采用产生实际 `S4@50k` 结果的 **2026-10-27 冷启动方案**，不是较早 `prepare/specs.py` 中的迁移方案（后者曾把 S4 记作 R0/I1，并使用 `2e-5`、warmup 300）。

**正确实验身份：`tools/style_matrix/prepare/cold_start.py`，S4 = R2/I1，scratch，50k。** 模型 S4 原来是随机初始化的 114M U-Net；本次唯一主动改变的初始化/主干，是将其替换为一次性裁剪的 MOSS 300M。优化、数据及损失尽量逐项保持。

| 参数 | S4@50k 原配方 | 新模型要求 |
|---|---|---|
| 训练来源 | 冷启动，非 P1/P2 | **直接从原始 MOSS 权重切片，首次更新发生在 300M** |
| Writer 表征 / 注入 | **R2 LocalCNN / I1 Spatial AdaGN** | 保留此功能组合 |
| 训练数据 | `exp-std/csv/train_top10_aug_sym.csv` | **同一 CSV 行集合、同一增强目标图**；仅重新编码 FLUX.2 latent |
| Writer / Script | Top10，原配置 3 书体 | 保持原映射，Writer 10+Null、Script 3+Null |
| 有效 Batch | **512** | **512**；可用梯度累积保持数学权重 |
| 训练步数 | **50,000 optimizer steps** | **50,000**（25.6M 次有放回样本曝光） |
| 学习率 | **全部参数组 `6e-5`** | **全部训练参数统一 `6e-5`**，不设主干/风格差别 LR |
| Optimizer | AdamW，weight decay **0.02** | 相同；`fused=True`（支持时） |
| LR Scheduler | warmup **1500**，50k cosine，min ratio **0.1** | 相同；终值 `6e-6` |
| EMA | 每步 `0.999` | 相同，不冻结风格分支 |
| Gradient clip | 全局 norm **1.0** | 相同，非有限梯度报错 |
| 时间采样 | `sigmoid(N(0,1))` | 相同 |
| FM | 直线插值 + velocity MSE | 相同；时间喂模型前乘 **1000** |
| 同字跨 Writer | `pair_fraction=0.30` | 相同，**仅采样** |
| 标准字形 | soft STD；`strong` shape bank | 相同，sigma 训练 `0.4–1.0`；评测 `0.65` |
| Dropout | `drop_all=.05`，`drop_writer=.08`，`drop_script=.08` | 相同；**STD 永不丢弃** |
| DropPath | 由原 S4 config 决定，默认 0 | 不新增随机深度 |
| 精度 / 编译 | BF16、`torch.compile` | 尽量沿用；需验证显存、数值与续训 |
| 原 S4 梯度检查点 | **关闭** | 默认关闭，靠 Microbatch/累积适配 48GB |
| 保存 / 评测 | 每 **5000** steps | 相同，含 raw/EMA/optimizer/RNG |
| 固定采样 | **Heun 50 steps**、shift=1、SDE=0、CFG=1 | 相同：**100 NFE**，不能偷换为 MOSS 官方 Euler/shift5/CFG3 |

> 原 S4 `R2/I1` 的三层风格注入来自 U-Net middle/decoder；新 MOSS 没有多分辨率 Decoder，故 **注入位置的移植是架构适配**，不能伪称逐层结构完全相同。

### 1.1 配对采样的准确语义

原 `PairMixtureSampler` 在一个 batch 中放入 `2 × floor(512×0.30/2) = 152` 个真实 A/B 端点。两张图具有相同**书体和汉字**，但 Writer 不同；配对端点来自无额外图像增强的真实 GT 行，剩余 **360** 行按原训练集分布采样。按原脚本的书体自然频率抽书体，再在合法字符/Writer 单元抽配对。

**配对只约束行索引。** 原 S4 每一行的 FM 时间、Gaussian noise、STD shape variant、Writer/Script dropout 均**独立**抽取；没有共享噪声、共享形变、对比损失或配对排序损失。迁移版严格照做。注意 Writer/Script 的实际置空率各为 `0.05 + 0.95×0.08 = 12.6%`，因为 all-drop 与各自 dropout 是独立抽样后取并集。

### 1.2 STD strong 的实际时序

使用现有 `assets/std_shape_bank_64.pt`（版本 2），按 `std_shape_index` 对齐原始训练行，分四档抽取：

| 全局 optimizer step | 原始 / tier1 / tier2 / tier3 |
|---|---|
| 0–9,999 | `0.30 / 0.35 / 0.30 / 0.05` |
| 10,000–49,999 | `0.20 / 0.25 / 0.40 / 0.15` |

这是输入条件增强，不是 GT 图像增强。不能额外加入 cutout、笔画破坏或拓扑标签，也不能将增强前后的字形错配到 GT。

## 2. 一次性剪枝：只读 5B 文件

### 2.1 固定小模型

| 组件 | 原始 | 目标 |
|---|---:|---:|
| Transformer layers | 42 | **30** |
| Hidden | 3072 | **896** |
| Attention heads | 24 | **7** |
| Head dim | 128 | **128（不变）** |
| FFN | 8192 | **2432** |
| Image latent channels | 128 | **128（不变）** |
| 图像 token（256×256） | 256 | **256（不变）** |

图像主干约 **301M**，不含 S4 模块及冻结 VAE。原始 Text Encoder 与 Transformer 内部 `text_embedder` 全部弃用。注意权重 safetensors 分片可能混合存放 Text Adapter；必须**按 key 过滤**，不能假设删除某个分片即可移除文本参数。

### 2.2 确定性 weight-only 规则

1. **层：**固定保留 `round(41×j/29), j=0,…,29` 对应的 30 个原始 block，包含首末层；不运行 5B 的数据前向。
2. **Residual hidden：**先定义每个权重矩阵的通道贡献为对应整行/整列的平方 L2 范数除以该矩阵的 Frobenius 范数平方。对已保留层的 Q/K/V/FFN 输入列、O/FFN-down 输出行及 embedding/head 的 residual 轴逐项求和（同类层取平均），按分数降序选 **896** 维；全部保留层、时间调制、输入输出投影共享同一 residual index 集 `R`。平分时取原始索引较小者，所有索引按原顺序写回。
3. **Attention：**每层对每个 128 维 head 的 Q/K/V 输出行及 O 输入列计算上述归一化平方范数之和，选 **7** 个完整 head；**head indices 不必等于 residual indices**。Q/K Norm 为 head_dim=128，不裁其维度。
4. **FFN：**每层对每个 neuron 的 up 行、gate 行、down 列分别计算归一化平方范数并求和，保留 **2432** 个 neuron。`ffn_up_gate` 的两个半区使用同一个 neuron 索引集，`ffn_down` 同步取列。
5. **切片：**`Q/K/V = W[head_rows,R]`；`O = W[R,head_rows]`；`FFN_up_gate = W[paired_ffn_rows,R]`；`FFN_down = W[R,ffn_indices]`。各 RMSNorm、time embedding、shared modulation 及 final head 按相同 `R`/组索引裁剪。
6. **禁止补新权重：**所有 surviving 主干张量必须为原模型对应切片（允许明确记录的 dtype 变换），不通过随机初始化、SVD 重训练或另行训练替换。新增 S4 条件模块才允许随机初始化。

以上是**可复现的 weight-only 结构选择**，不是理论最优通道选择；RMSNorm 归一化维度变更也意味着裁剪后无法函数等价。方案通过小模型的 50k FM 训练恢复，不虚构预剪枝精度保证。

权重读取使用 CPU `safetensors.safe_open` / mmap，逐分片操作并导出新模型；**5B 不进入 GPU，不 forward，不求梯度，不建 optimizer**。输出 `prune_manifest.json`：源 repo revision/sha、每层映射、`R`、head/neuron indices、每张量来源及目标形状、逐张量复制校验、模型参数总数。

## 3. S4 → MOSS 条件移植

### 3.1 内容路径（永远有效）

`g[B,1,64,64]` 沿用 S4 多尺度 Glyph CNN，产生 `p32[64] / p16[128] / p8[192]`。各尺度重采样到 16×16 并投影成 896 通道内容特征，加入 MOSS 的 `video_embedder` 图像 token。

`h0 = VideoEmbed(z_t) + P_g(p32,p16,p8)`。`P_g` 是**必须新建的 Transformer 接口**；它不等同于原 S4 的 U-Net `std_proj`。初始化幅度应与预训练图像 token 的 RMS 对齐并记录，不让任意随机大残差覆盖预训练主干。

### 3.2 Writer 路径：严格 R2

`Writer embedding (11×32) → Linear(32,64)`；对三尺度字形执行 `3×3 Conv → SiLU → 1×1 Conv`，与 Writer 向量按通道相乘，然后 `GroupNorm(num_groups=1)`，生成三组 64 通道局部场。

S4 的 `TokenPool` 产物在 **R2/I1** 的实际前向损失中没有消费者：I1 只使用 `state.fields`。可以保留用于诊断，也可以跳过其无效计算；不得将 TokenPool 擅自改成额外 Attention 条件。

### 3.3 空间调制：严格 I1 功能

在剪枝 MOSS 的第 **10、20、30** 个 block 后固定插入三处调制（从 1 开始计数）。将 token 恢复为 `[B,896,16,16]`，使用相应尺度的标准字形特征与 Writer LocalCNN 场，统一插值到 16×16。

`Concat(h, std, field) → Conv1×1(64) → SiLU → Conv3×3(2×896)`；拆为 `γ,β`：

\[
h\leftarrow h+m_w\,\mathrm{gain}\,(\gamma\odot h+\beta).
\]

`m_w` 必须由真实 Writer-ID 范围判断，Null Writer 时残差**严格等于 0**。旧内容主干的时间/Script 路由不读取真实 Writer；真实 Writer 只进入 R2/I1。

与原 S4 相同，I1 最后一层 `weight ~ N(0,10^-3)`，`bias=0`，用小模型的固定输入运行一次原 S4 式 `delta_rms/base_rms=0.1` gain 校准，校准只修改**新 S4 gain buffer**，不涉及 5B 权重。不要同时零初始化尾层和外部 gain，避免梯度断路。

### 3.4 Script 与时间

使用 S4 的独立 Script embedding（含 Null row）及投影，和时间嵌入相加后送入保留的 MOSS shared time modulation；Writer 不进入该共享路径。只生成图像 token 的 4D RoPE，不再创建 text token/mask。**FM 传给模型的时间是 `1000*t`**，避免双重乘 1000。

## 4. 数据、FLUX.2 VAE 和损失

训练 **只使用原 S4 Top10 CSV 行集合**，不加 393k 全量 Null Writer 回放；此举否则会改变科学问题、书体比例与 Writer 分布。先对原 CSV 做文件/样本身份审计，保持图像、字符、Writer、Script、`aug`、STD bank index 一致。

新数据文件仅做 **VAE 编码格式迁移**：

1. 从 CSV 对应的目标 PNG（包含原先已有的增强图）按官方 FLUX.2 前处理转换至 RGB/[-1,1]；不擅自反色、二值化、重裁剪。
2. 冻结 `AutoencoderKLFlux2`，缓存使用确定性的 posterior mode（不是每次重采样），保存该选择；`[32,32,32]` latent 先 **2×2 pack → [128,16,16]**，再按 FLUX.2 的 128 通道 BatchNorm 运行统计归一化。**禁止使用 SD-VAE 的 `0.18215` 缩放。**
3. 保存每行 latent、`img_id`、源 PNG hash、VAE sha、归一化/packing 版本、精度、索引映射。缓存只读；VAE 不随训练更新。
4. 反向解码时执行严格逆操作。用真实样本完成 encode→decode 视觉、范围与形状验收，保留重建上限指标。

训练每次完整 optimizer update：

\[
 t=\sigma(\mathcal N(0,1)),\quad \epsilon\sim\mathcal N(0,I),\quad
 z_t=(1-t)z_0+t\epsilon,\quad v^*=\epsilon-z_0,
\]

\[
\mathcal L_{\mathrm{FM}}=\frac1B\sum_{i=1}^{B}
\mathrm{MSE}\big(v_\theta(z_{t,i},1000t_i,g_i,w_i,s_i),v_i^*\big).
\]

只回归 **128 通道 velocity**，无方差分支，无图像、分类、骨架、Writer 排序和 KD 辅助损失。Loss 应以 FP32 累计。

**全局 batch=512 的精确累积：**在整批上生成 `t/ε/Writer Dropout/Script Dropout`，再按 Microbatch 切分；每个 micro 的 `sum(per_sample_mse)/512` 分别 backward，全部结束后才做一次 gradient clip、`optimizer.step()`、scheduler 和 EMA。最后不足 micro 的样本不能被错误等权。

## 5. 48GB 运行与完整训练计划

**单一路线：CPU 直接裁剪 → 在 48GB 上仅训练 300M 小模型，50k steps。** 新模型继承主干已有输出投影，不将其清零；新 S4 条件随机初始化。

- 建议先对 `microbatch=32/64/128/256` 执行**真实** full-step（包括 AdamW、EMA、保存、编译）容量探针，在留出数 GiB 安全空间条件下选实际最快者；`effective_batch` 永远 512。
- 原 S4 禁用 gradient checkpointing；本方案默认同样关闭。若容量不足，先缩 microbatch，不暗中改 optimizer、loss 或统计 BatchNorm。
- 原 S4 `torch.compile(mode='default')`。启动时验证编译产物、参数更新、保存恢复；无法编译是工程兼容问题，需要日志明示，不把 eager 与 compile 的速度混为一谈。
- `AdamW(weight_decay=.02)`；所有**可训练**参数统一 `lr=6e-5`；warmup 1500，cosine 至 50k，最低 0.1；EMA 每 optimizer step `.999`；clip 1.0；BF16。
- Seed **90**，固定 manifest。每 **5000** 步保存 raw+EMA+optimizer+scheduler+RNG+sampler 位置，不重新 warmup、不从 EMA 恢复 optimizer raw 权重。
- 50k 是固定完成预算，不用自动性能阈值决定继续/停止；数值溢出、数据错误、权重映射失败需停止报错，不能静默容错。

原 S4 的 `50k→85k` 采用**另外一次** 35k 续训、LR 重启（warmup 200、峰值 `3e-5`、终值 `3e-6`）；**本轮不默认加入**，避免偷换 50k 主实验。

## 6. 训练前强制审计（只涉及小模型）

1. **权重血缘：**5B 文件 sha 固定；301M 主干每个权重均可追溯源 key+切片 indices；非新增模块无随机权重；5B 从未 `.cuda()`、无梯度、无 optimizer/LoRA。
2. **形状及动力学：**`z [B,128,16,16]`、输入/输出 128 通道；RoPE head128；time 参数只乘一次 1000；训练方向 `t=1` 噪声 → `t=0` 数据。
3. **条件梯度：**字符 STD、Writer LocalCNN、Script 与 MOSS 主干均有非零有效梯度；Null Writer 时三处空间注入严格零；冻结路径没有 Writer 泄漏。
4. **S4 等价性：**`R2/I1` 正确、152 paired rows、强 STD bank、独立噪声/形变、Dropout `.05/.08/.08`；不出现 PairLoss/KDLoss。
5. **数据契约：**CSV ID/重复项/增强标记、Writer 0–9、Null=10、Script mapping、`std_shape_index`、VAE 版本一致；训练与评测无 GT 泄漏。
6. **梯度累积：**用同一固定 batch 比较 micro=512（若可运行）与 micro=64/128 的 loss、梯度、一次更新结果；允许 BF16 数值误差，禁止最后 micro 错权重。
7. **真实断点：**至少连续两次保存/恢复验证 optimizer、EMA、LR、RNG、采样器 step offset 不丢失。`torch.compile` 状态不污染保存权重 key。
8. **小模型可学习性：**训练前做几十步小数据诊断，检查 loss 有下降趋势、Writer swap 和 glyph swap 输出可分，但不把诊断步数计入正式 50k，也不对 5B 做任何更新。

## 7. 评测：严格同协议 RGB 对照

每 5k 从 EMA 导出固定图像面板。主评测首先保留 S4@50k 所用的 **heldout val100**（同字符/书家/书体/随机种子、50 Heun、CFG1、shift1），再独立运行原 `eval200_fixed`/后续 187 字×3 seeds 面板（若实际资产包含），**不得将样本集和种子不同的指标并排当成直接提升**。

**内容：**SSIM、LPIPS、Ink-IoU/Ink-SSIM、OCR、Skel-F1、笔画宽度、空洞、断裂和粘连分别报告。

**书家：**Writer Top-1、margin、E-G AUC/EER/mAP，以及固定字形/噪声/书体的 Writer swap；E-G 多种指标来自同一特征模型，不冒充多个独立验证器。

**开销：**完整端到端 images/s、DiT 单步 latency、Heun NFE100、VAE Decode latency、峰值显存；同时报告单次 50k 的 GPU 时间及数据预处理成本。

**必要对照：**在**相同 301M 架构、相同 S4 50k 配方、相同训练数据和随机种子**下，另跑一个随机初始化主干，独立量化权重继承收益。它是匹配科学对照，不是主线前置步骤，也不会修改已裁剪模型。

基准参考（历史 val100，均为旧 SD-VAE U-Net，不能未经协议统一直接与新 FLUX.2 模型排序）：S4@50k **SSIM 0.59875 / LPIPS 0.34055 / Ink-IoU 0.29513 / E-G 跨字 Macro 62%**。这些是检验点，不是必达门槛。

## 8. 最小开发与交付

新建隔离模块，**不要复用旧 U-Net `4ch` 假接口，也不要修改原 S4 主实验文件**：

- `src/moss_calli/model.py`：image-only MOSS blocks、时间与 RoPE、FLUX2 latent 输入输出。
- `src/moss_calli/condition.py`：Glyph CNN、S4 R2/I1、Script/null/dropout。
- `tools/moss_calli/prune_once.py`：CPU read-only 原权重、确定性切片、manifest、strict load。
- `tools/moss_calli/cache_flux2.py`：原 Top10 CSV 的 FLUX.2 latent 与精确映射。
- `tools/moss_calli/train_s4.py`：50k FM、B512 逻辑、完整 Resume/EMA/Logger。
- `tools/moss_calli/eval_s4.py`：原协议下 50-step Heun 与 RGB 指标。
- `tests/test_moss_calli_contract.py`：剪枝映射、null、时间、数据、累积、保存恢复。

交付：`small_init.safetensors`、`prune_manifest.json`、`train_config.json`、训练与评测 manifest、`step_050000_raw/ema`、50k 全曲线、原 S4 对照结果。正式记录中用 **“MOSS-Base 一次性裁剪初始化的 S4 训练”** 描述实验，避免宣称进行了不存在的教师蒸馏。

## 9. 原始依据（与本方案的工程选择分开）

- [S4 真正冷启动配置 `prepare/cold_start.py`](https://github.com/KiritoFD/DiT/blob/457c6bcb140f27bcea7d0c526869088cd7e73e8a/tools/style_matrix/prepare/cold_start.py)
- [训练器：FM、microbatch、EMA、clip、ckpt](https://github.com/KiritoFD/DiT/blob/457c6bcb140f27bcea7d0c526869088cd7e73e8a/tools/style_matrix/runtime/train.py)
- [配置与 optimizer 组（含历史配置误用说明）](https://github.com/KiritoFD/DiT/blob/457c6bcb140f27bcea7d0c526869088cd7e73e8a/tools/style_matrix/runtime/common.py)
- [S4 R2 / I1 的原实现](https://github.com/KiritoFD/DiT/tree/457c6bcb140f27bcea7d0c526869088cd7e73e8a/src/unet/style)
- [真实同字配对采样器](https://github.com/KiritoFD/DiT/blob/457c6bcb140f27bcea7d0c526869088cd7e73e8a/src/train/pair_rank.py)
- [STD shape bank 混合日程](https://github.com/KiritoFD/DiT/blob/457c6bcb140f27bcea7d0c526869088cd7e73e8a/src/utils/std_shape_aug.py)
- [Flow Matching 的真实时间/目标实现](https://github.com/KiritoFD/DiT/blob/457c6bcb140f27bcea7d0c526869088cd7e73e8a/src/loss/flow_matching.py)
- [S4@50k 原始评测汇总](https://github.com/KiritoFD/DiT/blob/457c6bcb140f27bcea7d0c526869088cd7e73e8a/docs/1029/full_report/README.md)
- [MOSS 原图像 Transformer 架构](https://github.com/OpenMOSS/MOSS-Image/blob/main/comfyui/moss-image/model.py)
