# MOSS-Calli-Prune｜工程实施手册

> **版本：** 2026-11-15 / Implementation V1  
> **用途：** 在单卡 48 GiB GPU 上，从 MOSS-Image-Base 的图像主干权重出发，完全不使用 Text Encoder，按照 S4 的书法条件训练经验进行结构化剪枝、邻阶段响应蒸馏和恢复训练。  
> **配套脚本：** [`moss_assets.py`](moss_assets.py)——仅下载及核验实际需要的预训练组件；**不是**完整训练器。  
> **实施边界：** 本文包含已核实、可直接执行的资源下载/核验命令，以及需要在现有 `KiritoFD/DiT` 仓库中实现的训练模块契约。未实现的 `tools/moss_calli/*.py` 在下文标为“待开发”，**不得直接当作已存在命令执行**。

## 0. 执行摘要与关键修正

最终权重谱系：

```text
MOSS-Image-Base (42L, 3072d, 24 heads, ~4.85B without text adapter)
      │  删除文本模块，接 S4 Glyph / Writer / Script
      ▼
P0: 冻结 4.85B + LoRA r16 + S4，2000 updates
      │  合并 LoRA；针对真实书法 FM 做剪枝校准
      ▼
P1: 36L × 1536d × 12h × FFN4096, ~1.044B，4000 updates
      │  Parent 响应离线缓存 → 剪枝 → 恢复
      ▼
P2: 34L × 1280d × 10h × FFN3456, ~691M，8000 updates
      │
      ▼
P3: 30L × 896d × 7h × FFN2432, ~301M，12000 updates
      │
      ▼
P4: 301M + S4 专项训练，50000 updates
      │
      ▼
MOSS-Calli checkpoint（不含 Qwen、不含 Text Adapter）
```

### 三项必须特别纠正

1. **Transformer 分片内包含 Text Adapter。** 下载原始 DiT 的三个 safetensors 时，无法在网络传输阶段只截取图像主干；必须下载三个完整分片，在**模型加载**时排除 `text_embedder.*`。`text_encoder/` 和 `tokenizer/` 则可完全不下载。
2. **FLUX.2 VAE 顺序是先 pack，再做 128 通道 BN。** 不应在原始 `32×32×32` latent 上做 32 通道 BN，也不能复用 SD VAE 的 `scaling_factor=0.18215`。
3. **S4 的 `pair_fraction` 是成对采样，不是 Pair Loss。** 不应未经消融就在训练目标中引入 Writer 排序、感知、分类或其他损失。历史 S4 的 `StdBank` 也是逐样本采样增强：相同字的配对样本**未自动保证使用完全相同的增强版本**。只有进行专门的同噪声差分实验时才应强制匹配增强。

---

## 1. 服务器环境与目录

以下命令适用于 Linux + NVIDIA GPU，假定在 **48 GiB 单卡机器**上执行。

```bash
nvidia-smi
python3 --version
python3 - <<'PY'
import torch
print('torch:', torch.__version__)
print('cuda runtime:', torch.version.cuda)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print('gpu:', p.name, 'vram GiB:', round(p.total_memory / 2**30, 2))
    print('bf16:', torch.cuda.is_bf16_supported())
PY
```

先检查驱动、CUDA 和 PyTorch 是否兼容，不应在正在运行其他实验的环境中直接升级 PyTorch。

推荐使用独立 Python 3.11 环境，**保留当前 DiT 的稳定环境**：

```bash
# 在已经进入 KiritoFD/DiT 仓库的前提下
export PROJ="$(pwd)"
python3.11 -m venv "$PROJ/.venv-moss"
source "$PROJ/.venv-moss/bin/activate"
python -m pip install --upgrade pip wheel setuptools
```

如果系统没有 `python3.11`，采用 Python 3.10+ 的现有解释器创建环境，不要修改系统 Python。

PyTorch 必须根据 `nvidia-smi` 的驱动和本机 GPU 选择相容的官方 CUDA wheel；**不要盲目复制另一台机器的 cu12x 安装命令**。MOSS 官方当前建议 PyTorch 2.9+、Diffusers 0.38+。例如在已经安装了兼容 PyTorch 2.9 的环境中：

```bash
python -m pip install \
  'diffusers>=0.38,<0.40' \
  'transformers>=5.3,<6' \
  'accelerate>=1.10,<2' \
  'safetensors>=0.6' \
  'huggingface_hub>=0.35' \
  'hf-xet' 'Pillow>=10' 'numpy' 'pandas' 'tqdm' \
  'scipy' 'scikit-image' 'einops' 'pytest'
python -m pip check
```

> `transformers` 包只因原版 `pipeline_moss_image.py` 的 import 和参考实现校验而安装。我们自写的 `NoTextMOSS` 生产训练器**不需要加载 Qwen 权重、Tokenizer 或运行文本模型**；抽离模型类后也不应依赖 `transformers`。VAE 则仍需 Diffusers。

目录布局建议：

```text
DiT/
  pretrained_models/
    moss_image_base_minimal/
      transformer/
      vae/
      pipeline_moss_image.py
      scheduler/
      asset_source.json
      asset_audit.json
  src/moss_calli/                 # 待开发
    model.py
    conditions.py
    vae_contract.py
    weight_loader.py
    prune.py
    fm.py
  tools/moss_calli/               # 待开发
    prepare_data.py
    cache_latents.py
    train_p0.py
    calibrate.py
    prune_export.py
    train.py
    evaluate.py
    audit.py
  assets/moss_calli/              # Git 忽略，不存重量文件
    data/
    latents/
    conditions/
    teacher_cache/
    runs/
    manifests/
```

**预留磁盘：** 预训练组件约 10.4 GB；全量 FP16 packed latent 约 24.0 GiB；加上剪枝 Parent、Optimizer、EMA、多个 checkpoint 和下载临时空间，建议至少 **150 GB 可用**。这不是训练显存要求。

---

## 2. 精准下载：只取 DiT、VAE、必要配置

### 2.1 官方来源及精确文件

模型：**`OpenMOSS-Team/MOSS-Image-Base`**，而非 SFT，也不是 `Qwen-Image`。

| 文件 | 用途 | 大小（约） |
|---|---|---:|
| `transformer/config.json` | 42 层、3072、24 head 等架构 | 240 B |
| `transformer/diffusion_pytorch_model-00001-of-00003.safetensors` | 主干参数分片 1 | 4.99 GB |
| `transformer/diffusion_pytorch_model-00002-of-00003.safetensors` | 主干参数分片 2 | 4.98 GB |
| `transformer/diffusion_pytorch_model-00003-of-00003.safetensors` | 主干参数分片 3 | 190 MB |
| `transformer/diffusion_pytorch_model.safetensors.index.json` | 张量 key→分片索引 | 40.3 kB |
| `vae/config.json` | `AutoencoderKLFlux2` 配置 | 838 B |
| `vae/diffusion_pytorch_model.safetensors` | FLUX.2 VAE（small decoder） | 250 MB |
| `pipeline_moss_image.py` | 原版 DiT、RoPE、Sampler、VAE inverse 参考代码 | 25.1 kB |
| `scheduler/scheduler_config.json` | 官方采样日程参考 | 494 B |
| `LICENSE` | 权重许可证归档 | 11.4 kB |

合计约 **10.4 GB**（十进制；实际文件大小及版本以 Hub 当前 revision 为准）。

**明确不下载：** `text_encoder/`（约 16.8 GB）、`tokenizer/`、`assets/`、SFT 版模型、单文件 ComfyUI 重打包、任何 Qwen 原模型。

**注意：** 以上三个 transformer 分片本身混存 `text_embedder.*` 张量。下载后由定制 loader 排除它们，不能在远端按 `text_embedder` key 下载；省下的是**整个 9B TE 的网络传输和磁盘成本**。

### 2.2 首选：配套脚本自动 pin revision

将提供的 `moss_assets.py` 放在 DiT 项目根目录（或执行时指定其实际路径）。

```bash
source .venv-moss/bin/activate
export MODEL_DIR="$PWD/pretrained_models/moss_image_base_minimal"

# 只请求远端元数据，打印将下载的文件及真实 commit SHA，不下载权重
python moss_assets.py inspect --root "$MODEL_DIR"

# 精确下载，使用刚查询的完整 commit SHA 锁定文件版本
python moss_assets.py download --root "$MODEL_DIR"

# 离线核对三个分片的 safetensors keys、索引映射、VAE BN 等
python moss_assets.py verify --root "$MODEL_DIR"

# 额外对所有本地文件计算完整 SHA256（需要读取约 10.4 GB）
python moss_assets.py verify --root "$MODEL_DIR" --sha256
```

`download` 会保存 `asset_source.json`（仓库 ID、commit SHA、精确文件清单），`verify` 生成 `asset_audit.json`。实际下载需要联网；配套脚本已经通过本地语法检查，但当前环境无法连通 Hugging Face，因此这里**不声称已实测完成 10GB 下载**。

若网络需要代理，优先配置本机实际可用的 `HTTPS_PROXY` / `HTTP_PROXY`，不要在文档中硬编码代理地址。模型公开下载一般不需要 token；遇到 Hub 限速可使用 `hf auth login`。

### 2.3 不使用配套脚本的官方 CLI

下列命令是完整的**精确文件列表**，不会下载 `text_encoder/`：

```bash
python -m pip install -U huggingface_hub hf-xet
export MODEL_DIR="$PWD/pretrained_models/moss_image_base_minimal"

hf download OpenMOSS-Team/MOSS-Image-Base \
  transformer/config.json \
  transformer/diffusion_pytorch_model.safetensors.index.json \
  transformer/diffusion_pytorch_model-00001-of-00003.safetensors \
  transformer/diffusion_pytorch_model-00002-of-00003.safetensors \
  transformer/diffusion_pytorch_model-00003-of-00003.safetensors \
  vae/config.json \
  vae/diffusion_pytorch_model.safetensors \
  pipeline_moss_image.py \
  scheduler/scheduler_config.json \
  LICENSE \
  --local-dir "$MODEL_DIR"
```

正式实验建议固定 revision：在 `hf download` 上额外加 `--revision <完整SHA>`；或者直接使用前述脚本自动解析并 pin SHA。裸 `main` 下载不是不可用，但版本不可复现。

**严禁用：**

```bash
# 会下载整个 27.2GB 包，包括 9B 文本编码器：不要这样做
hf download OpenMOSS-Team/MOSS-Image-Base
```

也不要直接调用 `DiffusionPipeline.from_pretrained(MODEL_DIR)`：这里是故意裁掉文本组件的**不完整 pipeline**，必须分别加载 Transformer 与 VAE，使用自定义无文本 forward。

### 2.4 下载成功的硬校验

```bash
find "$MODEL_DIR" -maxdepth 3 -type f -printf '%P %s bytes\n' | sort

test ! -d "$MODEL_DIR/text_encoder" || { echo 'ERROR: downloaded TE'; exit 1; }
test ! -d "$MODEL_DIR/tokenizer" || { echo 'ERROR: downloaded tokenizer'; exit 1; }

python moss_assets.py verify --root "$MODEL_DIR"
```

验证必须确认：

- 三个 `.safetensors` 文件都存在，键集合与 `weight_map` 完全一致；
- `video_embedder.weight`、`final_linear_video.weight`、42 层 `layers.*` 完整；
- `text_embedder.*` 在**原始分片中可见**，但在 NoText 模型的 state dict 中会被明确丢弃；
- VAE 的 `bn.running_mean` / `bn.running_var` 都是 128 维；
- Transformer 与 VAE 具有已记录的版本、配置和本地完整性校验。

---

## 3. 先落地两个独立、可验证的底层组件

### 3.1 `NoTextMOSS`：不要构建原始 9B 文生图 Pipeline

按 `pipeline_moss_image.py` 中的 `_RMSNorm`、`_Block`、`_RoPE`、`MOSSImageTransformer` 实现本地无文本版本。

需要保留原始模块名：

```text
video_embedder
rope
time_embedding
shared_block_modulation
layers.0 ... layers.41
final_norm_video
video_head_modulation
final_linear_video
```

删除：

```text
text_embedder.*
encoder_hidden_states
encoder_attention_mask
_text_projection_blocks
text-query/text-keys 的拼接逻辑
```

核心 forward **伪代码**：

```python
# 结构示意，不是完整可直接运行的生产实现
def forward(self, z_t, physical_t, g, writer, script):
    assert z_t.shape[1:] == (128, 16, 16)
    t_model = physical_t.float() * 1000.0
    time_vec, mod, head = self.original_time_path(t_model)
    x = self.video_embedder(z_t.flatten(2).transpose(1, 2))
    x = x + self.glyph_content_projection(g)
    rope = self.rope(16, 16, text_length=0, device=z_t.device)
    for i, layer in enumerate(self.layers):
        x = layer(x, rope, mod)
        if i in self.style_sites:
            x = self.s4_style_injection(i, x, g, writer, script)
    x = self.final_norm_video(x)
    x = self.original_video_head(x, head)
    return self.final_linear_video(x).transpose(1, 2).reshape(-1, 128, 16, 16)
```

**实现重点：**

- 原版 `MOSSImageTransformer.forward` 对每个样本循环，是为了处理长度不同的 text context。移除文字后，各样本都是固定 256 个图像 token，可以一次向量化整个 batch；不要机械保留逐样本循环。
- `rope` 的二维位置坐标与原版一致，`head_dim=128` 不变；每次生成时 RoPE phase 在 FP32 计算，再转换到实际 hidden dtype。
- 注意 MOSS 的 `_situ` **不是标准 SwiGLU**，不能换成 `F.silu(gate)*up`。
- `time_embedding` 采用原始高精度 sinusoid 过程（原码 float64 phase → float32 embedding），不要直接用原 U-Net 的不同时间 MLP。
- 保留六组 `shift_a/scale_a/gate_a/shift_f/scale_f/gate_f` 的顺序；所有 shared modulation 和 final head modulation 的维度及广播必须与官方相同。
- Q/K Norm 发生在 head 切分之后，不能在混合 head 维度上做不同的归一化。
- 输出是**速度场**，形状 `[B,128,16,16]`，不是 RGB、不是 epsilon 模型、也不是 32 通道 raw latent。

### 3.2 懒加载权重，按 key 白名单移除文本

优先利用原始 `*.index.json` 和 `safetensors.safe_open` 逐分片加载；不要构造原始文本分支后再为了删掉它增加一次 10GB 模型拷贝。

加载契约：

```text
源权重 key 分区：
  text_embedder.*   → DROP，必须显式登记
  其余原始 key    → LOAD，必须完整继承

新条件模块：
  glyph.*           → FRESH，显式初始化
  style_repr.*      → FRESH，显式初始化
  style_inj.*       → FRESH，显式初始化
  script.*          → FRESH，显式初始化

任何无法分类的源 key 或目标 key → ERROR
```

使用 meta-device / `accelerate.init_empty_weights` 构造模型，再以 `set_module_tensor_to_device` 或等价的逐键 assignment 装载，可以避免在 CPU 额外同时复制多套 5B 张量。实现时核对 buffer、RMSNorm 和共享张量的装载行为，不能单凭 `strict=False` 放行。

必须在 `source_manifest.json` 记录所有源/目标 keys、是否转换、shape/dtype、sha 和关键 tensor 值校验。

---

## 4. VAE 缓存：顺序、精度及最小实现

### 4.1 编码的唯一正确顺序

```text
灰度 PNG 256×256
    ↓ 复制到 RGB，转 [-1,1]
FLUX.2 AutoencoderKLFlux2.encode(...).latent_dist.mode()
    ↓ [B,32,32,32]
2×2 patchify / pack
    ↓ [B,128,16,16]
使用 VAE.bn.running_mean / running_var 做 128 通道归一化
    ↓ [B,128,16,16]
float16 packed latent 缓存（训练取出后转 float32 与噪声运算）
```

参考逻辑（核心张量运算，生产版还需要数据索引、异常处理及批次写盘）：

```python
import torch
from diffusers import AutoencoderKLFlux2

vae = AutoencoderKLFlux2.from_pretrained(
    MODEL_DIR, subfolder="vae", torch_dtype=torch.float32
).eval().to("cuda")

def pack2(z):
    b, c, h, w = z.shape
    assert c == 32 and h % 2 == 0 and w % 2 == 0
    return z.reshape(b, c, h//2, 2, w//2, 2).permute(0,1,3,5,2,4).reshape(b, c*4, h//2, w//2)

def unpack2(z):
    b, c, h, w = z.shape
    assert c == 128
    return z.reshape(b, c//4, 2, 2, h, w).permute(0,1,4,2,5,3).reshape(b, c//4, 2*h, 2*w)

@torch.no_grad()
def encode_moss(images_rgb_minus1_1):
    z = vae.encode(images_rgb_minus1_1.float()).latent_dist.mode()
    z = pack2(z)
    bn = vae.bn
    mean = bn.running_mean.view(1,128,1,1).to(z)
    std = (bn.running_var + vae.config.batch_norm_eps).sqrt().view(1,128,1,1).to(z)
    return (z - mean) / std

@torch.no_grad()
def decode_moss(z_normalized_packed):
    bn = vae.bn
    mean = bn.running_mean.view(1,128,1,1).to(z_normalized_packed)
    std = (bn.running_var + vae.config.batch_norm_eps).sqrt().view(1,128,1,1).to(z_normalized_packed)
    z = unpack2(z_normalized_packed * std + mean)
    return vae.decode(z).sample.clamp(-1,1)
```

**不要：**

- 直接 `vae.encode(...).latent_dist.sample()` 引入随机 posterior；本次固定采用 `mode()`；
- 在 raw 32 通道空间 BN；
- 使用 SD-VAE 的 `0.18215` 缩放；
- 在 `vae.train()` 下编码，修改 BN running statistics；
- 将灰度图像阈值化或反色之后再建立缓存；
- 同一个实验中混用 `small decoder` 和其他 VAE decoder 权重。

### 4.2 缓存形式

每张 `[128,16,16]` FP16 latent 占 65,536 bytes；393,486 张约 **24.02 GiB**。

推荐使用固定行序的 `np.memmap` 或可随机定位的 shards，而不是 39 万个独立 `.pt` 文件。

必须同时保存：

```text
latents.fp16.mmap
index.csv                 # row_idx,img_id,source_path,character,writer,script,sha...
valid_rows.npy            # 允许安全重启断点续缓存
latent_contract.json      # VAE revision/sha + BN + pack版本 + 像素/极性契约
```

先缓存 512 个随机样本做 VAE round-trip 和 pack/unpack 等价单测，再开始全量编码。必须记录真实重建质量和 ink topology，不能以“VAE 重建很正常”的经验替代本数据集实测。

---

## 5. S4 条件结构：从旧 U-Net 迁移哪些逻辑

可直接参考已有代码：

- `src/unet/style/representations.py`：R2（Writer × LocalCNN）；
- `src/unet/style/injections.py`：I1（Spatial AdaGN 类空间残差）；
- `src/unet/style/interface.py`：旧内容路径固定 Null Writer；
- `src/unet/data.py`：`StdBank` 的离线标准字形增强；
- `src/train/pair_rank.py`：`PairMixtureSampler`（**其配对采样**，不是排名损失）；
- `tools/style_matrix/runtime/common.py`：Global Batch 上统一 Draw `t/noise/dropout`；
- `src/loss/flow_matching.py`：物理时间方向、loss 及采样器。

**S4 机制不等于原卷积层可以直接放入 MOSS。** MOSS 256×256 只有 16×16 图像 token 网格，Transformer 各层不具备 U-Net 的 32/16/8 解码分辨率。

具体适配：

1. `g [B,1,64,64]` → 小 CNN，形成 32²/16²/8² 的 Glyph pyramid；内容投影使用 16² 特征，输出通道 = 当前 hidden。
2. R2 LocalCNN 保留 Writer embedding 与 Glyph pyramid 的交互，生成三个 64 通道风格图。
3. 在模型深度约 `0.36/0.64/0.93` 的三处 block 后插入空间调制：每处将对应风格图重采样到 16×16，再计算逐位置的 `gamma,beta`。
4. 注入器最终输出层零初始化，外部乘法增益初始化为 1；Null Writer hard mask 严格为零。
5. Script-ID 独立条件进入 shared time vector 或并行零初始化的时间适配层；Writer-ID 不进入共享主干时间向量。
6. 剪枝时将三处注入点映射到新的有效层号，条件模块的 hidden 输入输出通道随共享 residual indices 同步裁剪；其 64 通道局部表征权重可保留。

建议把三个 site 作为 `nn.ModuleList` 独立于主干 block 保存，避免层删除后 state_dict key 默默错位。记录：`old_layer_id -> new_layer_id -> site_id`。

### 条件检查

在完全相同 `z_t,t,g,s` 下替换 Writer-ID，必须能在风格注入之后观察到非零变化；Null Writer 的风格输出要求**精确为零**。在相同 `z_t,t,w,s` 下替换 `g`，应能检查到内容投影和 style representation 的梯度路径。

训练第 0 步新增输出投影零初始化，因而条件的生成结果可以暂时没有影响；这不应被误判为梯度坏了。应分别检查输出层梯度、其后上游梯度以及经历若干步更新后的条件变化。

---

## 6. P0：48GB 上冻结 4.85B 的 LoRA 适配

### 6.1 LoRA 精确挂载位置

仅对 42 个 block 里的以下 Linear 使用 Rank 16 / alpha 16 / dropout 0 的 LoRA：

```text
layers.<i>.proj.q
layers.<i>.proj.k
layers.<i>.proj.v
layers.<i>.proj.o
layers.<i>.proj.ffn_up_gate
layers.<i>.proj.ffn_down
```

每个 block 的 LoRA 参数量约 884,736；42 层约 **37,158,912**。并非全部约 4.85B 都要参与 AdamW。

不在 P0 对 `text_embedder`、VAE、完整 Qwen、输入内容图像以外的模块做训练。

**初始化：** A 使用标准 Kaiming/小随机初始化，B 初始化为零；使初始 LoRA 路径严格为零，不产生未知的随机位移。

### 6.2 冻结与梯度检查

```python
for p in model.backbone.parameters():
    p.requires_grad_(False)
# 然后再挂载 LoRA，确保 LoRA A/B 需要梯度
# Glyph / S4 / Script 参数需要梯度
```

注意实际工程中 `model.backbone` 的所有权和新增 LoRA 模块的层级关系，要确保上述冻结操作**不会把已经插入的 LoRA 一起冻结**。建议先冻结，再插入 LoRA，再按名称显式核对训练参数表。

P0 优化器参数只包含 `requires_grad=True` 的 LoRA 与条件参数。不能直接执行 `optimizer = AdamW(model.parameters())` 后以为冻结等于零开销；实际应显式传入可训练参数分组。

### 6.3 48GB 显存配置

| 项 | 配置 |
|---|---|
| 主干权重 | BF16，冻结 |
| VAE | 离线编码，训练期间不常驻 GPU |
| Microbatch | 1 |
| Effective Batch | 32，累积 32 |
| LoRA | r16 / alpha16 |
| Activation checkpoint | 逐 block，`use_reentrant=False` |
| Attention | PyTorch SDPA |
| 梯度 | 仅 LoRA / S4 条件及必要的剪枝 gates |
| Optimizer | AdamW，LoRA 参数状态优先 FP32 |
| FM Loss | FP32 累计 |
| Updates | 2,000 |

LoRA 权重与 BF16 基座的混合精度要经真实反向检查；若使用自写 LoRA，不要直接令 FP32 Linear 乘 BF16 输入而不处理 dtype。

**P0 采样与优化细节：** 固定 50% 全量书法（Null Writer）与 50% Top10（真实 Writer），这是新路线的适配期采样方案，不是旧 S4 的真实分布复刻。使用 LoRA LR `1e-4`、S4 条件 LR `1e-4`、AdamW `(β1,β2)=(0.9,0.999)`、`eps=1e-8`、weight decay `0.01`、global grad clip `1.0`、100 updates warmup 后 cosine。Writer/Script dropout 按 S4 逻辑施加在**真实 Writer** 的样本上；Null 样本始终保持 Null。

每 100 步记录：训练损失、梯度范数、GPU `max_memory_allocated/reserved`、是否发生峰值显存增长。开始时完整跑至少 20 次真实 optimizer steps，包括 backward、step、EMA 和保存；**仅仅跑通一个 `forward()` 不够**。

### 6.4 P0 结束合并

每个 LoRA 权重按 FP32 合并：

```python
merged = base_weight.float() + (B.float() @ A.float()) * (alpha / rank)
```

处理 Q/K/V/O/FFN 的所有权重后，再转换为目标 BF16 存盘。

同一批输入用合并前后的模型比较速度预测，记录最大误差和均方误差。由于 BF16 再量化不可能逐位等价，应把**实际量化偏差**独立记录；不能声称完全字节相同。

从 P0 起点到合并后的 full checkpoint 中，除显式训练的条件/LoRA 更新外，原始主干张量必须继承原版 MOSS。

---

## 7. P1–P3：结构化剪枝与相邻阶段响应蒸馏

### 7.1 预先固定每级结构

| 阶段 | Layers | Hidden | Heads | Head Dim | FFN | 更新数 |
|---|---:|---:|---:|---:|---:|---:|
| Parent | 42 | 3072 | 24 | 128 | 8192 | P0：2k |
| P1 | 36 | 1536 | 12 | 128 | 4096 | 4k |
| P2 | 34 | 1280 | 10 | 128 | 3456 | 8k |
| P3 | 30 | 896 | 7 | 128 | 2432 | 12k |

注意三处结构变化都要重新创建优化器；不同形状的 Adam moments 不能盲目迁移。EMA 同理，按剪枝后的参数结构重新初始化，再继续更新。**相同形状内的 resume 则必须完整恢复 optimizer/scheduler/EMA/RNG。**

### 7.2 重要性：不要在原生文本 MOSS 上算

每次剪枝的重要性评估都使用已经接入 S4 的 Parent，并针对真实书法样本计算。

固定 4,096 条训练样本，按实际书体和 Writer 分层；分成 microbatch 1 执行。扫描多组物理时间 `t`，不应只在一处高噪声时间测量。

对可删除的 head/neuron/residual 组，构造临时 scalar gate `a_j`，记录：

\[
I_j=\mathbb E\left|\frac{\partial\mathcal L_{FM}}{\partial a_j}\right|_{a_j=1}.
\]

这是对应组在当前结构下的一阶局部敏感度；采用 `torch.autograd.grad(loss, gate)` 或等价 hooks。**原 4.85B 参数无需生成或保留它们的 `.grad`**。只需梯度流经过计算图回到 gates。

残差通道的 gate 作用于所有被约束为同一 residual 坐标的层，不能每层独立选不同 residual indices。Attention 必须按完整 128 维 Head 删除，Q/K/V/O 同步；FFN `up/gate/down` 使用同一神经元索引。

层深度剪枝额外记录删除候选层后的实际速度场扰动及与邻接层的激活相似性，避免把“梯度小”直接理解为“整个层可删”。这是约束下的排序规则，不是对高压缩比的数学保证。

### 7.3 每次剪枝必须导出的审计数据

```text
parent_sha256
parent_arch.json
prune_target_arch.json
residual_keep_indices.npy
attention_keep_heads.json
ffn_keep_indices.json
layer_old_to_new.json
style_site_relocation.json
per_tensor_transfer.json
pruned_model.safetensors
forward_before_after.json
```

所有张量键都必须被分到 `TRANSFER`、`PRUNE`、`DROP_TEXT`、`FRESH_CONDITION` 或 `DERIVED_BUFFER`。多余键、漏键、shape 不匹配时应报错，不使用静默容错。

**RMSNorm 的特别注意：** 缩短 hidden 维度以后 RMS 统计的分母改变，即使保留通道权重，残差函数也不会严格相等。必须记录归一化变化带来的预测误差，并通过响应恢复训练弥补；不要以“权重切片一致”冒充“网络输出一致”。

### 7.4 Parent 响应缓存

在 Parent 推理模式下生成 4,096 条固定监督：

```text
(img_id, t, noise_seed, glyph_variant_id,
 writer_id, script_id, condition_drop_state,
 v_parent_fp16[128,16,16])
```

速度场缓存主体约 **256 MiB**。结合旧 latent mmap 可按 `noise_seed + t` 重建同一个 `z_t`，不必同时存储完整 `z_t`。

**绝不能用新的随机噪声生成 Child 的蒸馏输入。** Parent 和 Child 必须读同一组 `z_t,t,g,w,s`。Parent 必须来自完整的上一阶段 EMA，且运行 `eval()`，不启用训练 dropout。

生成完响应后，将 Parent 从 GPU 释放，再加载 Child；**不需要两套生成器同时驻留显存**。

### 7.5 恢复目标

主损失：

\[
\mathcal L_{FM}=\|v_{child}(z_t,t,g,w,s)-(\epsilon-z_0)\|_2^2.
\]

前 20% 恢复更新引入相邻 Parent 的固定响应项：

\[
\mathcal L=\mathcal L_{FM}+\lambda(t_{train})\,\|v_{child}-v_{parent}\|_2^2.
\]

恢复阶段最初通过真实 backward 的梯度范数，把 KD 对训练梯度的贡献校准到约 FM 的 10%，再线性降到零。应区分 “loss 数值占 10%” 与 “梯度范数占 10%”。

实际总更新数：P1 4k，P2 8k，P3 12k。后 80% 都只用真实 FM。没有任何“看见 SSIM 未到某一阈值就切换算法”的中途分支。

### 7.6 每级的显存策略

P1 约 1.044B BF16；普通 AdamW 的权重、梯度、两份 FP32 moments 占约 12.5 GB 十进制，加 EMA、激活、缓存仍应可放入 48GB，但必须用真实设备测试。P1 从 `microbatch=1` 起测，P2/P3 根据实测增大 microbatch；有效 batch 分别固定为 **128/256/512**。

**恢复阶段优化器初始配置（新路线的工程初值，非已验证最优超参）：** P1 / P2 / P3 主干初始 LR 分别设 `3e-5 / 2e-5 / 1e-5`，条件模块 LR `5e-5`；各阶段 AdamW `(0.9,0.999)`、`eps=1e-8`、weight decay `0.01`、grad clip `1.0`、300 updates warmup、cosine 至初始 LR 的 10%，EMA `0.999`。一旦训练启动，在该阶段内不因过程指标改动这些超参。各阶段导出实际 `param_groups`，确认每组参数都有梯度且无重叠。

所有阶段都只在整次 optimizer step 完成后：

```python
optimizer.step()
scheduler.step()
ema_update()
```

不可按 microbatch 次数更新 EMA 或 scheduler。

---

## 8. P4：完整 S4 专项训练

从 P3 EMA 初始化，固定 50,000 updates，主干参数不再剪枝。

| 配置 | 固定值 |
|---|---|
| 主损失 | Flow Matching MSE |
| 时间采样 | `sigmoid(N(0,1))`，`t_model=1000t` |
| 全局 batch | 512 |
| 条件 | STD soft / Writer-ID / Script-ID |
| Writer Null | 独立映射行，hard-zero style residual |
| `drop_all` | 0.05 |
| `drop_writer` | 0.08 |
| `drop_script` | 0.08 |
| 成对采样 | batch 的 30%，same-character + same-script |
| EMA | 0.999 |
| Grad clip | 1.0 |
| 主干 LR | `1e-5` |
| Glyph / Script LR | `2e-5` |
| Writer 表 LR | `5e-5` |
| S4 R2/I1 LR | `1e-4` |
| Scheduler | 300-step warmup + cosine |

**重要区分：** 之前总方案提出的 “30% 配对 + 50% Top10 普通 + 20% 全量 Null 回放” 是**本次新增的采样配方**，而不是 S4 已验证的原样比例。工程实现应把这三个来源独立计数、记录数据曝光，不能把它当作原版 S4 的同分布复现。

S4 的 `PairMixtureSampler` 只在有合法同字同书体跨书家组合的 script 上生成 pair。现在通用数据有 12 类书体，而某些书体可能不具备成对样本；需要修改 sampler，使无配对书体进入**非 pair 部分**并记录覆盖率，不得因为没有 pair 就丢弃该书体全部训练数据。应保持每个训练 step 的有效 pair 数量及成对来源分布可审计。

P4 默认不使用：Writer 分类器 loss、DINO、LPIPS、GAN、BCE+Dice、Rank-FM、手工笔画连通性权重。这些属于未来独立消融，不属于当前受控的 MOSS 权重继承实验。

---

## 9. 数值、性能、异常与恢复

### 9.1 明确时间方向

训练约定：

\[
z_t=(1-t)z_0+t\epsilon,\qquad v^*=\epsilon-z_0.
\]

- `t=0` 数据，`t=1` 纯噪声；采样从 1 积分到 0；
- 传入 MOSS 时间嵌入的是 `1000t`；
- 训练 loss 是 `velocity MSE`，不是 `epsilon prediction`；
- 不自动照搬官方推理 `shift=5` 到训练时间采样。先沿用 S4 的 Logit-normal，主评测固定一套采样器/NFE。

原版 MOSS 的 `MOSSImageScheduler` 包含训练格点对齐及推理 shift 逻辑；若复用其 Euler 采样，应保留这个约定。若沿用 S4 Heun，必须报告网络评估次数（NFE）。同模型的 `Euler-50` 与 `Heun-50` 不是等 NFE 比较。

### 9.2 随机状态与 Batch

同一次全局 batch 应提前生成：样本索引、`t`、FP32 噪声、Writer/Script dropout、STD 增强索引、pair 索引。随后才拆成各个 Microbatch。微批损失应按实际 `micro_batch_size / global_batch_size` 加权后 backward，**不能用未归一化的 microbatch 均值直接累加**。

在相同 seed 与 batch 配置下，调整 microbatch 不应改变这些随机变量。逐次记录全局 batch seed、sampler epoch 和 offset。

### 9.3 Checkpoint 内容

同形状内断点必须保存：

```text
model_raw / model_ema
optimizer / scheduler
step / phase / epoch / batch_offset
Python / NumPy / PyTorch CPU/CUDA RNG
sampler_state / std_bank_state
resolved_config / git_commit
model_arch / mapping_sha / latent_contract_sha
parent_ckpt_sha / parent_response_sha
```

要特别避免历史项目里出现过的静默错误：

- Writer 表有多个相互独立的槽位，却只恢复了其中一个；
- `num_writers + 1` 包含 Null 行，误以为是 `num_writers` 行；
- 跨阶段初始化时没有把 Style 分支从 Parent 一起继承；
- 训练 spec 字段与 optimizer LR 字段名不一致，静默回退默认 LR；
- 切换 LR horizon 时没有正确恢复 scheduler 的 `last_epoch`；
- `freeze_backbone=True` 意外把刚加的条件分支也冻结；
- 缓存数据的 Writer/Script ID 没有按真实映射重编码。

每一次正式恢复先执行模型张量身份差异报告，并检查同一次 batch 的完整前向数值与梯度路由。

### 9.4 性能与故障定位

| 现象 | 优先检查 |
|---|---|
| 48GB OOM | 是否错误常驻 VAE、模型是否双份加载、P0 的原 5B 是否生成梯度、是否逐 block checkpoint |
| 权重加载显示大量 missing keys | 是否误用了原版 text-to-image class / 是否没有白名单审计 |
| VAE 输出全白或全黑 | RGB 极性、[-1,1] 归一化、pack/BN 顺序、Decoder 是否和 Encoder 同版本 |
| FM Loss 不下降 | 物理 `t` 与 `1000t` 是否混淆、速度方向是否错号、latent 归一化是否重复 |
| Writer 换了仍无差别 | S4 新模块是否需要梯度、Null mask 是否误作用于有效 Writer、gain 是否双重归零 |
| Writer 特征变强但字形变差 | 检查 glyph 替换的反事实 FM 风险，不直接加大 Writer LR |
| Frag 降但字更粗 | 结合笔宽、粘连、OCR、Ink-IoU，不能只看 Frag |
| checkpoint 无法 resume | optimizer group 数/顺序、EMA、Scheduler、RNG 与 sampler offset |
| 吞吐与预期相差大 | 数据 mmap page fault、Python per-sample loop 未删除、torch.compile recompilation、GPU 利用率 |

训练前做 20–200 次真实 optimizer steps 的容量基准，把 `allocated/reserved`、forward/backward/optimizer 分时和是否 OOM 写入日志；不预先给出未实测的运行小时数。

---

## 10. 可复现的测试顺序与最终验收

**所有阶段固定执行，下列测试是防止错误实施，不是选择不同研究路线的“晋级决策树”。**

### T0：下载与权重键

执行 `moss_assets.py verify`，检查图片主干 tensor 集合完整、TE 权重目录不存在、VAE BN 为 128 通道。记录源 revision 和文件哈希。

### T1：无文本模型 forward

构建随机 `[B,128,16,16]` 输入，通过全部 42 层产生同形状输出。检查 `B=1,2`、`dtype=bf16/fp32`、`t=0.1/0.5/0.9`，并且每个结果均有限。

### T2：VAE round-trip

512 张真实灰度图，依次执行：RGB预处理 → VAE mode → pack → BN → inverse BN → unpack → Decoder。记录 SSIM、PSNR、Ink-IoU 和 Frag，以及手动对照官方逆操作的逐张量误差。

### T3：S4 梯度路径

冻结主干，确认 Glyph、Writer 表、R2、I1、Script 的参数在合适的初始训练步骤上具有有限的非零梯度。Null Writer 残差严格零，且 Writer ID 映射不会越界。

### T4：P0 LoRA

真实训练 20 步，然后保存和恢复；校验主干原始权重未被优化器更新、LoRA 合并在目标精度下输出误差已记录。

### T5：剪枝索引

在小尺寸仿真模型上测试任意合法 hidden/head/FFN 索引；在实际模型上核对完整 Q/K/V/O、GLU gate/up/down、RMSNorm、modulation、输出层的形状一致性。RMSNorm 变化不要求零前向误差，但所有权重继承必须能回溯到 Parent 的明确切片。

### T6：响应缓存

相同 Parent + 同一 `z_t,t,g,w,s` 两次计算输出一致；Child 从缓存中获取的输入和 Parent 存储时一致。缓存写入原子提交，防止中途中断留下貌似完整的文件。

### T7：连续训练和恢复

P1/P2/P3/P4 各阶段记录真实样本曝光、FM、KD 梯度比、EMA、LR、训练速度与峰值显存；同结构断点恢复的下一步随机输入与不中断训练一致。

### T8：最终评测

保留历史 S4/S5/K 的固定评测，另使用统一新测试集。报告：

- 内容：SSIM、LPIPS、OCR Top-1、Ink-IoU；
- 拓扑：断裂/粘连分开统计、骨架 F1、笔宽比；
- 书家：独立 E-G AUC、Writer Top-1、margin、同字 Writer-swap；
- 工程：参数量、峰值显存、实际 NFE、端到端生成延迟；
- 归因：P0/P1/P2/P3/P4 统一 fixed-noise RGB 面板，以及 Parent→Child 的 velocity 扰动。

不同 VAE 的 FM loss 不在同一标度上，不拿本模型绝对 FM 数值与旧 SD-VAE S4 做横向排名。Writer 评测不能只取训练损失或同一 Writer 监督器的自我指标。

---

## 11. 实际开发与运行顺序

先建立最少依赖，不要一开始搭一个全功能训练框架。按下面的文件落地顺序开展工程：

| 顺序 | 产物 | 通过后可以做什么 |
|---|---|---|
| 1 | 精准下载 + `asset_audit.json` | 验证权重来源与磁盘预算 |
| 2 | `NoTextMOSS` + weight loader | 5B 不含 TE 的前向 |
| 3 | VAE contract + latent cache | 全量训练数据准备 |
| 4 | S4 Glyph/R2/I1 + Null/Script | 条件梯度审计 |
| 5 | LoRA r16 + P0 训练器 | 冻结主干 2k steps |
| 6 | 重要性 Gates + Taylor 校准 | 产生可审计 pruning indices |
| 7 | 剪枝 export + Parent response cache | P1/P2/P3 权重连续迁移 |
| 8 | 统一 FM trainer + EMA/resume | 4k→8k→12k→50k 全流程 |
| 9 | 历史评测适配器 | 报告真实内容—风格收益与成本 |

实际调度文件只串行连接这些阶段；训练完成以 checkpoint + manifest 的原子完成标志为边界，不依赖手动登录时的状态判断。

**命名建议：** `moss_calli_no_te/{p0_lora,p1_1044m,p2_691m,p3_301m,p4_s4_50k}`，所有阶段的 `resolved_config.json` 应包含完整 source revision、数据版本、剪枝映射 hash、模型架构、优化器参数组、采样器和评测口径。

---

## 12. 来源与版本锁定

1. [MOSS-Image-Base 官方模型文件](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/tree/main)
2. [Transformer 文件与分片](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/tree/main/transformer)
3. [VAE 文件与配置](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/tree/main/vae)
4. [官方 `pipeline_moss_image.py` 源码](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/blob/main/pipeline_moss_image.py)
5. [官方 VAE `AutoencoderKLFlux2` 实现](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/autoencoders/autoencoder_kl_flux2.py)
6. [Hugging Face CLI 精准下载文档](https://huggingface.co/docs/huggingface_hub/guides/cli)
7. [DiT/S4 的 R2 与 I1](https://github.com/KiritoFD/DiT/tree/main/src/unet/style)
8. [S4 训练与日志入口](https://github.com/KiritoFD/DiT/blob/main/tools/style_matrix/runtime/common.py)
9. [S 系列正式实验结论](https://github.com/KiritoFD/DiT/blob/main/docs/1028/CONCLUSION_AND_NEXT_PHASE_20261028.md)

**版本冻结原则：** Hugging Face 由 `asset_source.json.revision` 固定，DiT 由 `git rev-parse HEAD` 固定，PyTorch/Diffusers/Accelerate/PEFT 由 `pip freeze` 固定。某个依赖升级或更换 VAE 均应建立新实验身份，不在同一条已启动训练链中静默更新。
