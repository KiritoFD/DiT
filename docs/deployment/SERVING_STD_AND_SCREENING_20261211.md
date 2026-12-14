# 3090 线上服务升级、STD 全量重建与多权重/参数筛选说明（2026-12-11）

本文档记录 `2026-12-11` 针对 [书法生成对照册.pdf](file:///L:/BaiduNetdiskDownload/%E4%B9%A6%E6%B3%95%E7%94%9F%E6%88%90%E5%AF%B9%E7%85%A7%E5%86%8C.pdf) 缺字与坏字问题的完整排查、推理专用 STD 词库重建、`3090` 线上 `tmux` 多权重服务部署、10 权重 × 4 参数筛选对照以及后续评估与调优建议。

---

## 1. 线上服务部署现状（3090）

- **运行机器**：`ssh 3090`（NVIDIA RTX 3090 24GB，工作目录 `/root/Workspace/DiT-serving-S4`）
- **守护方式**：`tmux` 会话 **`dit_s4_serve`**
- **监听端口**：`7860`（`http://0.0.0.0:7860`）
- **启动脚本**：`/root/Workspace/DiT-serving-S4/tools/serving/run_s4_3090.sh`
- **服务入口**：`/root/Workspace/DiT-serving-S4/tools/gradio_ui/app_s4.py`
- **推理 STD 库**：`/root/Workspace/DiT-serving-S4/assets/serving/std_bbox64_cjk_v2`
- **默认推理参数**：
  - 默认模型：`pair110 · 默认`
  - 默认书家/书体：`王羲之 / 行书`（`writer=1`, `raw_script=3`）
  - `CFG = 2.0`、`采样步数 = 50`、`采样器 = heun`、`SDE gamma = 0.0`、`自动转繁体 = True`、`eval_sigma = 0.65`
  - 解码器：优先加载各 checkpoint 自带 `decoder_ema` / `decoder`，未携带时使用 `pretrained_models/sd-vae-ft-ema`（`VAE9K` 路径亦保留在服务目录）。

### 1.1 线上挂载的全部 10 个模型

| 序号 | UI 标签 | 数据集 / 训练阶段 | 步数 | 3090 路径 |
|---:|---|---|---:|---|
| 1 | `96 binary · 30k` | 96 机器 binary 数据集（浓墨风格） | 30,000 | `assets/serving/96_binary30k/checkpoints/0030000.pt` |
| 2 | `merged_v4 · 40.6k` | `top8_merged_v4` 合并集 | 40,672 | `/root/Workspace/DiT/assets/top8_merged_v4_20261127/runs/S4_top8_merged_v4/checkpoints/0040672.pt` |
| 3 | `clean_v5 · 60.6k` | `top8_clean_v5`（v4 + 20k 清洗续训） | 60,672 | `/root/Workspace/DiT/assets/top8_clean_v5_train_20261128/runs/S4_top8_clean_v5/checkpoints/0060672.pt` |
| 4 | `pure_clean · 50k` | `top8_pure_clean`（68,384 行纯净集） | 50,000 | `/root/Workspace/DiT/assets/top8_pure_clean_20261129/runs/S4_top8_pure_clean/checkpoints/0050000.pt` |
| 5 | `flux_full · 50k` | `flux-full`（124,486 行全量 Klein 清洗集） | 50,000 | `/root/Workspace/DiT/assets/flux-full/runs/S4_top8_flux_full/checkpoints/0050000.pt` |
| 6 | `full100 · 基线` | `flux-full` 100k 基线 | 100,000 | `assets/flux-full/runs/S4_top8_flux_full_100k/checkpoints/0100000.pt` |
| 7 | `fg_alpha0.5 · 103k` | `flux-full` 前景加权 `α=0.5` 后训 | 103,000 | `/root/Workspace/DiT/assets/flux-full/runs/S4_top8_flux_full_posttrain_1203_foreground_alpha05/checkpoints/0103000.pt` |
| 8 | `slotcell_sqrt · 103k` | `flux-full` 槽位 `√n` 重采样后训 | 103,000 | `/root/Workspace/DiT/assets/flux-full/runs/S4_top8_flux_full_slotcell_a05_treat/checkpoints/0103000.pt` |
| 9 | `Qwen-area115k · 完整度` | `flux-full` Qwen-area 完整度后训 | 115,000 | `assets/flux-full/runs/S4_top8_flux_full_posttrain_1206_hz_qwen_area_matched_mix50/checkpoints/0115000.pt` |
| 10 | `pair110 · 默认` | `flux-full` STD-envelope-pair 后训 | 110,000 | `assets/flux-full/runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt` |

> 上述 10 个权重均已通过 `num_writers=8`、`num_scripts=3`、`vae_scaling_factor=0.17382`、`vae_shift_factor=1.22703` 兼容性核对。

---

## 2. 缺字排查与 `std_bbox64_cjk_v2` 构建细节

### 2.1 原 `std_bbox64_8105_v1` 缺字原因

原 [书法生成对照册.pdf](file:///L:/BaiduNetdiskDownload/%E4%B9%A6%E6%B3%95%E7%94%9F%E6%88%90%E5%AF%B9%E7%85%A7%E5%86%8C.pdf)（50 首诗 × 8 书家 × 3 模型 = 1,200 张）共出现 **471 条** 缺字跳过记录，涉及 **35 个唯一汉字**：

`個妝峯嶺巖帶掛楓橫減滄漸潤濃燒爐牆臥蓮藍複鄉鉤銅錘鐘鑿閒闌關頭鬆鶯鷺鸝`

- **直接原因**：服务默认开启 `自动转繁体`（`opencc.OpenCC('s2t')`），将诗句中的简体字转为繁体；而旧推理库 `std_bbox64_8105_v1`（28,244 键）仅基于《通用规范汉字表》`std_8105.txt`（8,105 个简体字）+ 原训练库 13,302 个 `(script_id, char)` 键构建。凡是 `s2t` 产生且未出现在原训练库对应书体中的繁体字，均会触发缺字跳过（例如「鷺」在原训练行书库存在、但在楷/草库缺失，因此仅在楷/草跳过）。

### 2.2 新库 `std_bbox64_cjk_v2` 规格

- **路径**：`3090:/root/Workspace/DiT-serving-S4/assets/serving/std_bbox64_cjk_v2`（磁盘占用 `340M`）
- **总键数**：**`84,372`** 个 `(script_id, char)` 键
  - **原训练 STD `13,302` 键**：从 `assets/top8_merged_20261127/std_bbox64` **逐字节原样保留**（`filecmp` 全量校验通过，不改变任何训练分布）。
  - **新增推理补全 `71,070` 键**：覆盖以下字符集的并集（共 28,318 候选字，剔除字体无字形位 582 键，渲染失败 `0`）：
    1. `tools/charsets/std_8105.txt`（8,105 字）
    2. `OpenCC`（`s2t`、`s2tw`、`s2hk`、`t2s`）对 `std_8105` 与原训练字表的全部转换字
    3. Unicode CJK 基本区 `U+4E00..U+9FFF`（20,992 字）
    4. Unicode CJK 扩展 A 区 `U+3400..U+4DBF`（6,592 字）
    5. Unicode CJK 兼容表意文字 `U+F900..U+FAFF`（512 字）
- **字体级联与简繁校正**：
  - `0 (楷)`：`simkai.ttf` → `NotoSerifCJK` → `NotoSansCJK`
  - `3 (行)`：`STXINGKA.TTF` → `FZSTK.TTF` → `simkai.ttf` → `NotoSerifCJK` → `NotoSansCJK`
  - `8 (草)`：`MaShanZheng-Regular.ttf` → `ZhiMangXing-Regular.ttf` → `FZSTK.TTF` → `simkai.ttf` → `NotoSerifCJK` → `NotoSansCJK`
  - 仅在 `simkai.ttf` 等中文字体未覆盖而回退到 `NotoSerifCJK` / `NotoSansCJK` 时，按字符是否属于 `std_8105` 区分优先取 **SC (`#2`)** 或 **TC (`#3`)** 字形。
- **渲染几何与极性**：严格复用 `src/utils/std_soft_glyph.py` 的 `render_base_mask`（512px、`font_ratio=0.79`、真实墨迹外接框 `fit_ink_bbox(256)`、`BOX` 下采样至 64×64、墨=255 / 背景=0，运行时 `eval_sigma=0.65`）。
- **验证**：对照册全部 50 首诗（407 个简体字 + `s2t` 繁体共 542 个唯一字 × 楷/行/草 3 书体）在 `std_bbox64_cjk_v2` 中缺失数为 **`0`**。

---

## 3. PDF 灾难结果归因（模型/采样/数据 vs STD）

对原 PDF 中的典型坏字（`一、雨、浥、色、桃、個、鸝、鷺`）抽查 STD 原图，**STD 本身全部笔画清晰完整**。坏字主要由两类原因造成：

1. **推理 `CFG = 1.0` 引导不足导致随机碎裂与缺笔（如 `雨、浥、色、柳`）**
   - 在 `CFG=1.0` 下，公式退化为无额外引导放大（`v = v_u + 1.0*(v - v_u)`）。
   - 固定同一模型 `pair110`、同一 `seed=0`、同一 STD，仅将 `CFG` 从 `1.0` 提高到 **`2.0`**，王维《送元二使安西》（颜真卿/楷）中原本碎裂的 `雨`、残缺的 `色`、丢失三点水的 `浥` **全部恢复完整清晰**。
2. **个别字存在训练集错标污染（如 `一`）**
   - `一` 的 STD 为干净一横，但所有模型/书家均把 `一` 画成方形乱块。
   - 核查 `3090` 训练集 `assets/flux-full/train.csv` 中全部 **357 张** 标为 `character='一'` 的 `train256` 图像：**316 / 357（88.5%）** 外接框高宽比 `h/w > 0.5`（抽查前 5 张为「七、恒、祝、丢、随」等错标图），仅 41 张为扁横。此问题属于训练数据标签污染，需在数据清洗层按字形/OCR 与宽高比过滤，无法仅靠推理侧解决。

---

## 4. 筛选与复测产物索引

1. **10 首诗复测对照册（`CFG=2.0`, `std_bbox64_cjk_v2`）**：
   - 文件：[书法生成对照册_10首_cjk_v2_cfg2.0.pdf](file:///L:/BaiduNetdiskDownload/%E4%B9%A6%E6%B3%95%E7%94%9F%E6%88%90%E5%AF%B9%E7%85%A7%E5%86%8C_10%E9%A6%96_cjk_v2_cfg2.0.pdf)（21 页、240 张、缺字 0）
   - 覆盖原 `full100`、`Qwen-area115k`、`pair110` 三模型 × 8 书家。
2. **10 权重 × 4 推理参数 × 5 首诗筛选对照册**：
   - 文件：[书法生成筛选对照册_5首_10模型_4参数.pdf](file:///L:/BaiduNetdiskDownload/%E4%B9%A6%E6%B3%95%E7%94%9F%E6%88%90%E7%AD%9B%E9%80%89%E5%AF%B9%E7%85%A7%E5%86%8C_5%E9%A6%96_10%E6%A8%A1%E5%9E%8B_4%E5%8F%82%E6%95%B0.pdf)（81 页、1,600 张、缺字 0）
   - 4 组推理参数：`CFG=1.0 (50步 Heun)` | `CFG=1.5 (50步 Heun)` | `CFG=2.0 (50步 Heun)` | `CFG=2.0 (30步 Euler · SDE=0.15)`
   - 5 首诗：《大林寺桃花》《绝句》《送元二使安西》《望庐山瀑布》《山行》

---

## 5. 现有质量评估手段与参数/权重建议

### 5.1 仓库质量评估体系
- **像素/墨迹/拓扑**（[src/eval/metrics.py](file:///g:/GitHub/DiT/src/eval/metrics.py)、[src/eval/metrics_ink.py](file:///g:/GitHub/DiT/src/eval/metrics_ink.py)）：`SSIM`、`MSE`、`LPIPS`、`ink_iou`、`ink_ssim`、`ink_retention`、`skel_iou`、`frag_ratio`、`topology_split`、`hole_ratio`。
- **风格与身份**（[src/eval/style/metrics.py](file:///g:/GitHub/DiT/src/eval/style/metrics.py)）：`E-G`（ResNet18 书家分类器 AUC / EER / Margin）、`Style-FID/KID`、`cross_char_retrieval`（mAP）、`hwd_cn`、`style_mmd`、`xctacc`、`Density/Coverage`、以及 `Hinge-S/L` 与 `Quill` 笔迹几何特征。
- **内容与 MLLM 审计**：读光 OCR / PP-OCR（草书不作硬门槛）、`Qwen3-VL-8B` pair/trio 缺陷审计、对照册盲审与 Gradio 三项人工评分。
- **可复现协议**（[src/eval/protocol.py](file:///g:/GitHub/DiT/src/eval/protocol.py)）：规范 JSON SHA256 `eval_id` + `DONE.json` 校验。

### 5.2 推荐权重与 CFG 边界
- **综合推荐**：`pair110 · 默认`（Train SSIM `0.6640` / heldout Ink-IoU `0.3076` / Frag `1.1606`）；`Qwen-area115k`（Frag `1.0083`）作完整度备选；`fg_alpha0.5`、`full100` 作稳健候补；`96_binary30k` 作浓墨风格候补。
- **CFG 建议**：推荐维持在 **`1.8 ~ 2.2`**（默认 `2.0`）。不建议直接拉到 `3.0+`，因 `app_s4.py` 的 CFG 仅在 `writer_id` 上做外推，过高 CFG 易导致笔画偏粗僵硬、飞白与连带自然感丧失及局部伪影放大。

---

## 6. 3090 常用运维命令

```bash
# 查看 tmux 会话与进入实时输出
ssh 3090 "tmux ls"
ssh -t 3090 "tmux attach -t dit_s4_serve"   # 退出请按 Ctrl+b 然后 d

# 查看服务日志
ssh 3090 "tail -n 50 /root/Workspace/DiT-serving-S4/logs/gradio_s4.log"

# 重启线上服务
ssh 3090 "pkill -f 'tools/gradio_ui/app_s4.py' || true; tmux kill-session -t dit_s4_serve 2>/dev/null || true; tmux new-session -d -s dit_s4_serve 'cd /root/Workspace/DiT-serving-S4 && ./tools/serving/run_s4_3090.sh > logs/gradio_s4.log 2>&1'"
```
