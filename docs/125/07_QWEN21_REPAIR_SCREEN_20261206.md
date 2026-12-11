# Qwen-Image-2.1 Turbo筛查与两轮后训练：证据导览（2026-12-06）

主协议、模型身份、耗时、完整topology-screen指标及两条mix50 checkpoint/eval合同见[规范结果页](../method/research/results.md#qwen-image-21-turbo筛查协议运行身份与边界)。此页保留prompt/screen形态差异和训练后图像观察。数值以本地原始JSON/CSV为准。

## 1. 模型与四提示词小筛查

模型为4090端`/root/Workspace/xy/qwen-calli-20261023/model`，`QwenImage21Pipeline`（Qwen-Image-2.1 Turbo）；当前训练GT作输入，不递归使用模型输出。10个宋徽宗楷断笔候选，8 steps、`true_cfg_scale=1.0`、seed90、512²、CPU offload；完整sample sigma和原始四提示词逐字保存在[summary JSON](assets/qwen21_repair/summary.json)，逐图指标见[CSV](assets/qwen21_repair/metrics.csv)，[Poster](assets/qwen21_repair/poster.png)。

| 标签 | 设计意图 | SSIM | Ink-IoU | Frag | ink-retention | missing/merged | accepted |
|---|---|---:|---:|---:|---:|---:|---:|
| `wire_weld` | 同笔画断端以2–3px细线连接 | .9639 | .9118 | .9923 | .9311 | .2/.0 | 0/10 repair-like |
| `topology_close` | 强制闭合但要求原字形/笔宽不变 | .7288 | .3100 | .7827 | .3477 | 6.6/1.8 | 0/10 |
| `turbo_steps` | 分步定位断口、锁宽、核对笔画 | .9653 | .9151 | .9846 | .9367 | .2/.0 | 0/10 repair-like |
| `english_action` | 英文约束仅补断端并保留墨迹 | .9753 | .9355 | 1.0077 | .9594 | .0/.0 | 0/10 repair-like |

三个最小干预prompt几乎不改断笔；拓扑闭合变成整体重绘，不能作为无损补笔。多prompt墨迹并集保持墨量但改动88.7–93.5%像素，仍不是局部焊接。

## 2. 形态后处理试验

灰度腐蚀(3×3椭圆核)等效于256×256黑墨膨胀1px。10例中1px使连通块下降10/10，但retention .4531、missing 5.1、merged 2.1；并入GT后retention=1却引入重影/过墨。原始均值、每像素记录和图见[1px JSON/CSV/Poster](assets/qwen21_dilate1/)。

逐图面积匹配10例比较半径0–12，选择binary ink area最接近GT的半径。raw→area-match Ink-IoU `.303→.380`、Frag `.783→.683`、soft-ink `.677→1.067`，missing仍4.1、merged1.7。它只校总墨量，错误字形/拓扑会一起变粗。每字面积、半径和图片ID见[screen JSON](assets/hz_qwen_stroke_align_screen/summary.json)、[CSV](assets/hz_qwen_stroke_align_screen/metrics.csv)、[比较图](assets/hz_qwen_stroke_align_screen/area_match_compare10.png)。

## 3. 训练后固定面板视觉观察

第一轮raw-topology mix50 [Kai9 Poster](assets/hz_qwen_posttrain/poster.png)显示`持、樂、荷、藏、調、駭`大体接近pair110，未见稳定新增断口修复；`穡、紈、輶`变细或缺墨。第二轮area-matched mix50另有[独立Poster](assets/hz_qwen_posttrain_area_matched/poster.png)。两者都只显示复用eval200的宋徽宗楷9项；poster JSON记录每格路径/指标。VAE9k属于同一U-Net的decoder override。数字及终态以规范结果页和[`latest_posttrain_20261206.json`](../method/evidence/latest_posttrain_20261206.json)为准；不从GT像素指标单独判定审美。

## 4. 复现资产与证据顺序

- 四提示词：`assets/qwen21_repair/{summary.json,metrics.csv,poster.png}`。
- 1px形态处理：`assets/qwen21_dilate1/`。
- topology-close 300/1,980例：`assets/qwen21_topology_300/`、`assets/qwen21_topology_full/`，含summary、逐例CSV及top30 Poster。
- area-match screen：`assets/hz_qwen_stroke_align_screen/`，含原始GT/Qwen/area-match对比、逐图数据和样本包。
- mix50训练后局部画廊：`assets/hz_qwen_posttrain/`、`assets/hz_qwen_posttrain_area_matched/`及各自poster.json。

复核时先看`docs/method/evidence/latest_posttrain_20261206.json`中的resolution/config/identity/completion/metric-SHA，再看相应原始CSV/JSON；不要把target screen图、raw mix训练图和area-match训练图互相代替。训练计划或旧live-step记录不是终态证明。
