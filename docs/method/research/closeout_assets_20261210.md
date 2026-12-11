# DiT 已完成项目资产收尾（2026-12-10）

DiT按用户指令进入完成态瘦身。Workspace顶层仅保留`/root/Workspace/DiT`这一DiT目录；不将历史中间checkpoint、eval图、缓存和VAE变体作为项目资产长期保留。训练输入、三个指定部署checkpoint、stock VAE、推理STD、代码与少量文档保留。

## 保留资产

- 服务checkpoint：full100@100k（SHA256 `5473c2d582e1856d36ee7ba18b939d447f35214e201527ec9714053c8352c4e0`）、Qwen-area115k（`20a35348db80e339b8b573676eb21e7c6ae2e7544a3d275ffd3c6d6b031b2237`）、pair110@110k（`f3a27082dad814df76f5c2e9f798b7dc3e6f9dc16fc843b3544689198ea00588`）。pair110是历史部署合同里的默认候选。checkpoint用途和评测边界见[模型身份](../../deployment/models.md)。
- stock `sd-vae-ft-ema`（scale `.17382337054525954`，shift `1.227033472576295`）、推理STD `assets/serving/std_bbox64_8105_v1` 和服务代码 `tools/gradio_ui/`。
- 124,486张256×256清洗训练图、同量原始输入图、CSV/metadata/验证文件：`data/clean_v5_20261128/`。`assets/flux-full/train256`链接至清洗输出。
- 主训练CSV、clean_v2_57k、共享latent、area-match及topology训练输入位于`assets/flux-full/`；WikiArt v35的5,000张子集在`data/wikiart_v35_train512/`。

## 已删除的完成项目中间资产

按“训练数据保留、其他完成项目中间结果默认删除”的指令，清理了旧DiT和DiT_old、ChipDiff-main、clean_v5旧分散目录、旧closeout/S5 bundle、VAE9k、除三份指定权重外的flux-full旧run、legacy96和final_random评测输出。旧HCSU、UNIFIED_RAW源副本按迁移验收后从4090移除；3dtex由用户明确授权，在4090和3090均删除。关键删除范围与字节口径见[cleanup manifest](../../maintenance/cleanup_manifest.csv)。

## 指标与事故记录

- V46 runs_5050@40k在复用开发面板的点值：SSIM `.5351`、LPIPS `.3947`、InkIoU `.2249`、MSE `1.0054`。它不是独立测试；模型和生成样图已按完成项目规则删除。
- D1c@1000 checkpoint曾误删且无法按原权重恢复；保留指标：N=100、SSIM `.59457`、LPIPS `.34621`、InkIoU `.28857`、OCR top1 `77.78%`。评测图片二进制已按完成项目规则删除，不能称该结果可复算。
- DiT_old v34十checkpoint曾因未看RETAIN标记被误删，之后从备份tar恢复并与tar成员SHA对照；最后旧目录和恢复包也按用户指令删除。误删前inode SHA没有采集，故身份只能对备份tar来源核对。
- runs_5050曾被整树清理误删，后从临时3090副本恢复校验，最终随旧checkout清除。相关约束违反和恢复过程保留在manifest；归档临时副本之后也已删除。

本轮只处理文件和文档；不检查、不停止或修改4090进程、服务、GPU，也不检查3090运行状态。
