# S4 / S5 / K 完整训练配方（2026-11-15 归档）

> 本文按**事实来源**汇总三条主线的训练配方、数据契约、权重身份与结论边界，供交接和复现。
> 配方字段来自各段真实 `spec.json` / `plan.json`（P125、matrix64、focused85k、abc_20261031），
> 数值来自 [1030p125.md](../1030p125.md)、[1027.md](../1027.md)、[docs/1028/CONCLUSION_AND_NEXT_PHASE_20261028.md](1028/CONCLUSION_AND_NEXT_PHASE_20261028.md)、[ckpts.md](../ckpts.md)。
> **不把计划写成完成**；评测数字必须连同协议/集合一起读，禁止跨集合横比。
>
> 本文件只写代码/配置/文档级内容；权重、latent、PNG 等大资产不入库（见 `.gitignore`）。

---

## 0. 三条线一句话定位

| 线 | 本质 | 机器 | 终点权重 |
|---|---|---|---|
| **S4** | matrix64 的 from-scratch 50k：局部表征 + 空间 AdaGN（repr=2 / inj=1），Top10 书家、3 书体 | 4090 | `matrix64/4090/S4/0050000.pt`（与 `imported_4090/S4` 同 SHA `b4dc1e4f…`）；85k 续训只跑到 51024 |
| **S5** | matrix64 的 from-scratch 50k：局部表征 + Cross-Attention（repr=3 / inj=1），Top10 书家、3 书体 | 48 | 48 `matrix64/48/S5/0050000.pt`；后续 48_v3 focused85k 续到 85000（`S5_0085000.pt`） |
| **K** | P125 通用预训练 + Top10 后训练（P75）后再由 C31-A 从 P3A@20k 延长到 43429 步；**47 writers / repr=2 / inj=3** | 4090 | `abc_20261031/execution/runs/A/checkpoints/0043429.pt`，sha `41e1f501…9519e97` |

⚠ **命名坑**：文献里「S5」有两个含义——
1. matrix64 的 S5 臂（repr=3 / inj=1，Cross-Attention）；
2. P125 方案文档里把目标架构写成「S5 Local Attention + Cross-Attention」，实际 P0 spec 是 **R2(Writer×Local CNN) × I3**（repr=2 / inj=3），见 `1030p125.md` 第 3 节备注。
本文按**实际 spec 字段**为准，不按别名。

---

## 1. 公共底座（S4 / S5 / K 共用）

| 项 | 值 | 出处 |
|---|---|---|
| 架构 | `latent_cnn_unet_v1`，FM (`objective=flow`) | 各 spec `config.architecture` |
| channels | `[192, 384, 576]`，`num_res_blocks=4` | S4/S5/P0 spec |
| VAE | `pretrained_models/sd-vae-ft-ema`，`vae_scaling_factor=0.18215`，`shift=0` | 各 spec；`Data.md` 的 VAE 契约 |
| batch / microbatch | `512 / 512`（4090 24G 实测 19–21GiB）；96 新实验改 512/256 | `1030p125.md` §53；`new8_S4_scratch.json` |
| seed | `90` | `ready.json` contract / 各 spec |
| compile | `True`（原线）；96 新实验 false（torch 2.13 先避编译） | spec |
| gradient checkpointing | **off** | `ready.json` contract |
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments` | **禁用**（铁律：显存不够只调小 microbatch） | `run_p125.sh` 注释；用户 2026-11-15 再次确认 |
| LR schedule | cosine；`min_lr_ratio=0.1`，`warmup=1500`（focused85k）/ `1000`（new8） | spec |
| EMA | `ema_decay=0.999`，`ema_interval=1`，`ema_warmup=True` | spec |
| 梯度裁剪 | `grad_clip=1.0` | spec |
| latent 契约 | SD-VAE `posterior.mode()*SF` 存盘，`decode(z/SF)`；`PROVENANCE.json` 记 SF/SHIFT | `Data.md`；4090 `assets/*/latents/PROVENANCE.json` |
| STD 条件 | `std_bbox64`（14999 张 64×64，ink=255/bg=0，σ=0.65 软字形） | `Data.md`；推理包 README |
| 形变增强 | `std_shape_aug=strong`，`std_shape_bank.pt`（2.8G，seed=90，**本地重建不跨机传**） | `Data.md` §std_shape bank 配方 |
| 评测 | val100（100 字，SSIM/LPIPS/Ink-IoU/frag）、187 字×3seed、E-G/OCR；**不同协议不可混比** | `1030eval.md`、`Current.md` |

### 1.1 三套 remap 不能混

| 线 | writer 数 | char remap | callig remap | font remap |
|---|---:|---|---|---|
| S4 | 10 | `assets/u100_pretrain_20261024/tables/char_remap.json` | `assets/style_matrix_20261027/cold50k/4090/callig_remap.json` | `…/tables/font_remap.json`（0/3/4→0/1/2） |
| S5 | 10 | 同上 | `assets/style_matrix_20261027/matrix64/48/callig_remap.json` | 同上 |
| K / P125 | **47** | `assets/p125_20261030/char_remap_p125.json` | `assets/p125_20261030/callig_remap_p125.json` | 同上 |

`font_remap.json = {"0":0,"3":1,"4":2}`：原始 script_id 0/3/4（楷/行/隶）→ 模型内部 0/1/2。
K 的 47 writer 槽位在 UI 中曾被误展开成 47 个书家；实际只有 0–9 具名，见 `ckpts.md` 2026-11-15 修复记录。

---

## 2. S4：matrix64 from-scratch（4090）

### 2.1 50k 主配方

来源：4090 `assets/style_matrix_20261027/matrix64/4090/specs/S4.json`（矩阵计划）与
`assets/style_focus_85k_20261029/4090/specs/S4.json`（85k 续训 spec，架构同构、沿用同数据）。

| 字段 | 值 |
|---|---|
| `initialization` | `scratch`，`source=''` |
| `style_matrix_repr` / `style_matrix_injection` | `2 / 1`（局部表征 + 空间 AdaGN） |
| `num_writers` / `num_scripts` | `10 / 3` |
| `data_csv` | `assets/u100_p1p2_20261025/p2_train.csv`（23,485 行，canonical Top10，SHA `976b573d…`） |
| `latent_shards_dir` | `assets/generic48_kxl_top10_20261022/latents`（25 shards / 124,894 行） |
| `std_soft_root` | `assets/generic48_kxl_top10_20261022/std_bbox64` |
| `std_shape_cache` | `assets/u100_pretrain_20261024/std_shape_bank.pt`，`strong` |
| `eval_csv` | `assets/u100_pretrain_20261024/validation_val100.csv` |
| lr / horizon | `6e-5` / 50k（matrix64），85k 续训 spec 为 `lr=6e-5, lr_decay_steps=85000, max_steps=85000` |
| ckpt / eval | 每 5,000 步 |
| identity | `focused_S0_S4_S5_85k / arm=S4`；parent 是 scratch 50k、`schedule_restart origin=50000 horizon=35000 peak_scale=0.5` |

### 2.2 实际执行边界

- matrix64 阶段：**S4@50k 完成**且有 `.done` 与 100 字 EMA 评测（`ckpts.md` 2026-10-28 表）。
- focused85k 阶段：从 50k 软链接分叉完整恢复 raw/Optimizer/EMA/RNG，**实际只跑到 51,024 步**被 24h 安全上限停住（rc=75，checkpoint 完整）。`S4_0051024.pt` 与 `matrix64/…/S4/0050000.pt` / `imported_4090/S4/0050000.pt` 的后两者同 SHA，说明 50k 权重是同一份。
- 因此「S4@85k」**不存在**，对照集只能用 S0@85k / S5@85k。

### 2.3 结果（val100，matrix64 50k 阶段）

| Arm | SSIM↑ | LPIPS↓ | Ink-IoU↑ | Frag↓ |
|---|---:|---:|---:|---:|
| S0@50k（对照） | 0.6027 | 0.3395 | 0.2859 | 2.627 |
| **S4@50k** | **0.5988** | **0.3405** | **0.2951** | **2.299** |
| S5@50k（48） | 0.5975 | 0.3425 | 0.2851 | 2.385 |

S4 的 Ink-IoU / Frag 优于 S0，但 SSIM 略低；**S0 仍是 S 组内容质量最强基线**。

---

## 3. S5：matrix64 from-scratch（48）+ focused85k 续训

### 3.1 50k 主配方

来源：48 `assets/style_matrix_20261027/matrix64/48/specs/S5.json`（矩阵计划）与
48_v3 `assets/style_focus_85k_20261029/48_v3/specs/S5.json`（85k 续训，本机 `ssh 48` 读取）。

| 字段 | 值 |
|---|---|
| `initialization` | `scratch`，`source=''` |
| `style_matrix_repr` / `style_matrix_injection` | **`3 / 1`**（局部表征 + Cross-Attention） |
| `num_writers` / `num_scripts` | `10 / 3` |
| `data_csv` / latents / std / bank | 与 S4 同一套 Top10 数据契约，见 §2.1 |
| `callig_remap_json` | `assets/style_matrix_20261027/matrix64/48/callig_remap.json` |
| lr / horizon | `6e-5` / 85,000（48_v3 续训 spec，`warmup=1500`） |
| ckpt / eval | 每 5,000 步 |
| output | `assets/u100_p1p2_20261025/p2_runs` |

### 3.2 实际执行边界

- matrix64 阶段：**S5@50k 完成**、`eval200fix` 187 字 EMA 评测齐全（`ckpts.md` 2026-10-28 表）。
- focused85k 阶段：**S5@85k 完成**（48 `48_v3/runs/S5/checkpoints/0085000.pt`，1,847,756,091 bytes，step=85,000，`.done` sha `47221ecc…`）。推理自包含包里的默认模型原本就是它。
- 85k 曝光口径：三模型各追加 17,920,000 样本曝光，CSV/seed90/B512 两机核对一致（`Data.md` focused85k 契约）。

### 3.3 结果边界

- S5@50k val100：0.5975 / 0.3425 / 0.2851 / frag 2.385（见 §2.3 表）。
- 书写领域指标首轮里 S5 的 **E-G 身份核验点估计最好**（`docs/1029/domain_metrics/REPORT.md`），但 S7 的 Style-FID 更低；不能把「分布指标更好」等同于「身份更好」。
- 统一 E-G×OCR 重测（107 面板）里历史 MoYi 4ch@80k 双轴最强，主线 K 为 75.94/77.78；跨 n（100 vs 187）禁止直接排名。

---

## 4. K：P125 → P75 → C31-A（4090，47 writers）

K 不是一个 from-scratch 单段，而是**五段 P125 + 一段 C31 延长**的链。所有段共用
`ready.json` contract：`p125 v1 / global_batch 512 / seed 90 / compile True / num_writers 47 /
latent_root assets/p125_20261030/shards_all`，且 `stage_p*.csv` 由 `p125_stages.json` 定义。

### 4.1 阶段链（真实 spec）

| 段 | spec / plan | init | 起点 | stop | 数据 | lr / horizon | 关键差别 |
|---|---|---|---|---:|---|---|---|
| **P0** | `specs/P0.json` / `plan_a` | `scratch` | — | 50,000（用户裁定收刀，原计划 100k） | `stage_p0.csv`（通用 47 writer 全量，Top10 槽位不训练） | `7e-5 / 100k` | `repr=2 / inj=3`，47 writers；ckpt 每 10k |
| 桥 | `tools.p125.init_p1_table` | — | `P0/0050000.pt` → `p1_init.pt` | — | — | — | Top10 表行扰动 + 风格分支迁移 |
| **P1** | `specs/P1.json` / `plan_b` | `stage_transfer` | `p1_init.pt` | 5,000 | `stage_p1.csv`（70/30 混合） | `1e-5 / 5k` | `transfer_style=True`，ckpt 每 2.5k |
| **P2** | `specs/P2.json` / `plan_b` | `stage_transfer` | `P1/0005000.pt` | 15,000 | `stage_p2.csv`（Top10 专项，50/50 槽均衡 + pair 0.3） | `1e-5 / 20k` | ckpt 每 5k |
| **P3A** | `specs/P3A.json` / `plan_c` | `stage_transfer` | `P2/0015000.pt` | 20,000 | `stage_p2.csv` | `1e-5 / 20k` | 纯 FM 对照尾段 5k |
| **P3B** | `specs/P3B.json` / `plan_c` | `stage_transfer` | `P2/0015000.pt` | 20,000 | `stage_p2.csv` | `1e-5 / 20k` | `kind=joint`，FM + 弱 E-G（pilot 校准权重 3.82e-5 ≈ FM 2%）；**实际 `eg_skipped=true` 空转**，见下方坑 |
| **K = C31-A** | `abc_20261031/specs/A.json` / `plan.json` | `stage_transfer` | `P3A/0020000.pt` symlink fork + resume | **43,429** | `stage_p2.csv` | `1e-5 / 25k`，`schedule_restart origin=20000 horizon=25000 warmup=200 peak_scale=1.0` | 旧配方延长；实际 LR group 1e-5/5e-5/5e-5/2.5e-5；三评测点 25k/35k/45k，最终落盘 43429 |

执行入口（4090）：
```bash
cd /root/Workspace/xy/DiT
bash assets/p125_20261030/run_p125.sh          # plan_a → p1_init → plan_b → P3 fork → pilot_eg → plan_c
# 随后 abc_20261031 的 serial plan 继续 A → B/C
python -u -m tools.style_matrix.runtime.serial --plan assets/abc_20261031/plan.json --execute
```
`run_p125.sh` 明确禁用 `expandable_segments`；每段切换前删 `execution/clock.json` 重置段内墙钟。

### 4.2 K 的数据契约（与 S4/S5 不同）

| 项 | K / P125 | S4 / S5 |
|---|---|---|
| writer 槽 | **47** | 10 |
| char/callig remap | `char_remap_p125.json` / `callig_remap_p125.json` | u100 tables / cold50k / matrix64-48 |
| latents | `assets/p125_20261030/shards_all`（1.5G）+ `latents_trusted`（234M） | `generic48_kxl_top10_20261022/latents`（982M） |
| train CSV | `stage_p0.csv` → `stage_p1.csv` → `stage_p2.csv`（分阶段，非单一 p2_train） | 单一 `p2_train.csv` |
| eval | `validation_val100.csv`；另有 heldout187×3seed、OCR/E-G 面板 | val100 / 187 字面板 |
| null writer | `null_writer_rows=True`，P0 有 null slot | `null_writer_rows=False` |

### 4.3 K 链结果（val100，正式 serial 口径）

| 边界 | 累计步 | SSIM | LPIPS | Ink-IoU | E-G 身份 |
|---|---:|---:|---:|---:|---:|
| P0@50k | 50k | 0.5573 | 0.3841 | 0.2258 | 53.69（≈随机，符合设计） |
| P1@5k | 55k | 0.5636 | 0.3735 | 0.2440 | 72.22（+18.5pp，混合迁移是身份最大来源） |
| **P2@15k** | 120k | **0.5857** | **0.3527** | **0.2723** | **77.77** |
| P3A@20k | 125k | 0.5857 | 0.3528 | 0.2725 | —（尾部 5k FM 无变化） |
| P3B@20k（名义 E-G） | 125k | 0.5881 | 0.3505 | 0.2745 | 仅诊断 |
| C31-A@25k | — | 0.5914 | 0.3478 | 0.2829 | 本地 20 样本 OCR Top-1 80% |

**K 最终交付点**：`A/0043429.pt`（step 43429）。它是 D 计划（D1/D1b/D1c/D2/D3）、GAR/GARL/GARU、以及推理服务默认 ckpt 的共同起点。
`delta`/`ema` 视角下 368/368 生成器张量被用作「K 原貌」审计基线。

### 4.4 诚实边界（必须一起读）

- val100 字符**全部在 Top10 训练集内**；P75 用了 120k 步（S 家族 50k 的 2.4 倍）在已见字内容上仍落后 from-scratch S0/S4 约 0.015–0.02 SSIM。
- 通用预训练的卖点是**未见字泛化与书家忠实度**，但 **Unseen 两集评测一直未构建**；所以 P75/K 的成败不能用 val100 直接判死，也不能宣称已胜。
- E-G 身份：P2@120k 77.77 仍落后 S0@50k 82.13 / S5@50k 87.98。
- P3B 名义「FM+弱 E-G」实测 `eg_skipped=true` 空转（EG 参数未进 resolved_config），其 0.5881 只能当 FM 变种子对照；不能写成「E-G 有效」。
- 口径冲突：S0@85k 有 0.5963（serial in_mem_eval，正式）vs 0.6081（eval_p125 skimage）两个 SSIM；LPIPS 0.3373(Alex) vs 0.3421(VGG)。**正式比较一律 serial 口径**。

---

## 5. 复现最小清单（不含大资产）

| 用途 | 必读文件 |
|---|---|
| 各段参数唯一事实源 | `assets/p125_20261030/specs/P{0,1,2,3A,3B}.json`、`assets/abc_20261031/specs/{A,B,C1,C2}.json`、`assets/style_focus_85k_20261029/{4090,48_v3}/specs/{S4,S5}.json` |
| 阶段顺序与 fork | `assets/p125_20261030/{plan_a,plan_b,plan_c}.json`、`run_p125.sh`、`assets/abc_20261031/plan.json` |
| 数据契约 | `ready.json`、`p125_stages.json`、`p125_manifest.json`、`Data.md` |
| 权重身份 | `ckpts.md`、`docs/HANDOVER_20261115_96_new8.md` |
| 评测口径 | `1030eval.md`、`1027.md`、`docs/1028/CONCLUSION_AND_NEXT_PHASE_20261028.md` |
| 推理服务 | `scripts/ops/serve_inference.sh`、`scripts/ops/cpolar_tunnel.sh`、`scripts/ops/tunnel_local.sh` |

本地救援副本（不入库）：`M:/DiT/rescue_4090_20261105/small/_rescue_small_20261105/` 含上述 P125/ABC specs、plan、评测 JSON、日志与 remap 表；J 盘 `DiT_raw_full_20261115/` 为全量原始/清洗数据（分片 + 合并包）。

---

## 6. 已知坑（复现时先避）

1. **两套 S5 命名**：P125 文档别名 ≠ matrix64 实际 repr=3/inj=1；以 spec 为准。
2. **S4@85k 不存在**：只有 51,024；不要拿它和 S0/S5@85k 横比。
3. **K 的 47 writers ≠ 47 具名书家**：UI 只列 0–9 具名 + null(=47)；切换 ckpt 要刷新选项。
4. **三套 remap 不可混**：K 用 p125 表，S4 用 cold50k 表，S5 用 matrix64-48 表；`strict=False` 吞键后报正式成绩是禁止的。
5. **P3B 的 E-G 空转**：`eg_skipped=true`，不得当作 E-G 正效应证据。
6. **跨协议不可横比**：val100(100字) / eval200fix(187字) / heldout187×3seed / E-G 分数各有身份；SSIM 实现（skimage vs serial）与 LPIPS 网络（Alex vs VGG）也不同。
7. **不要跨机搬 2.8G std_shape_bank**：按 `Data.md` 配方本地重建，`source_index_sha256` 自动一致；4090 上行到 48 只有 ~440KB/s。
8. **禁用 `expandable_segments`**：显存不够调 microbatch；`run_p125.sh` 与 96 的 `start_new8_train.sh` 都显式 unset。
9. **入口相对导入**：训练必须用 `python -m tools.style_matrix.runtime.train` / `.serial`，直接跑文件会 `ImportError: attempted relative import`。
10. **checkpoint 完成判定**：必须有 `.done` 原子标记；未落盘步数不算 checkpoint，`.done` 之前不宣布完成。

---

## 7. 2026-11-15 之后的派生实验（new8，不是 S4/S5/K 的延续）

96 双 4090 48G 上另起 **S4 架构从头训 + 新 8 书家 / 4 书体（含草书）** 协议：
`initialization=scratch`、无 source、8 writers、4 scripts、16,428 行新 CSV、batch 512/256、
`std_shape_aug=off`、50k 步。它与本文三条主线**只共享架构与流程，不继承任何权重/remap 语义**。
完整交接见 [HANDOVER_20261115_96_new8.md](HANDOVER_20261115_96_new8.md)。
