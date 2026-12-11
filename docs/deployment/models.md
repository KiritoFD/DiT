# 训练与在线模型身份

以下是2026-12-09从4090生产进程、checkpoint marker和3090独立服务目录核对的状态。

| 标签 | checkpoint | bytes | SHA256 | VAE绑定 | 用途 |
|---|---|---:|---|---|---|
| full100 | `assets/flux-full/runs/S4_top8_flux_full_100k/checkpoints/0100000.pt` | 1,851,288,137 | `5473c2d582e1856d36ee7ba18b939d447f35214e201527ec9714053c8352c4e0` | stock `sd-vae-ft-ema`, scale=.17382337054525954, shift=1.227033472576295 | 主线100k回滚基线 |
| Qwen-area115k | `assets/flux-full/runs/S4_top8_flux_full_posttrain_1206_hz_qwen_area_matched_mix50/checkpoints/0115000.pt` | 1,851,282,428 | `20a35348db80e339b8b573676eb21e7c6ae2e7544a3d275ffd3c6d6b031b2237` | 同一stock VAE合同 | 墨量/完整度场景对照 |
| pair110 | `assets/flux-full/runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt` | 1,851,288,892 | `f3a27082dad814df76f5c2e9f798b7dc3e6f9dc16fc843b3544689198ea00588` | 同一stock VAE合同 | 当前服务默认开发点 |

三个checkpoint均以EMA加载并同时驻留GPU。生产源码没有decoder override，三份实际都使用stock `sd-vae-ft-ema`。pair110是首轮A/B development candidate。`ckpts.md`仍记录 `accepted_model=false` 和LPIPS/严格骨架评测边界，服务默认身份不能解释成科学上的正式接受。VAE9k曾是可选decoder资产，已在完成项目清理中删除；当前合同为stock VAE。

4090只读推理STD位于 `assets/serving/std_bbox64_8105_v1/`。共28,244个键，覆盖楷/行/草各8,105常用literal字符，同时保留基础库其他旧键。新增14,942个键经字体级联近似渲染，属于推理补充，不代表训练时同分布字形。完整来源和构建参数见服务器同目录 `provenance.json` 与仓库 `tools/gradio_ui/build_full_std.py`。

3090 `/root/Workspace/DiT-serving-S4` 已逐项验证三份checkpoint大小和SHA与4090 marker一致。所有checkpoint都以EMA载入。VAE stock配置、safetensors、bin与4090生产VAE实际symlink目标逐文件SHA一致。生产STD直接从4090再复制到3090临时验证目录，28,244 PNG的逐文件解码像素manifest SHA两端均为`2f994da0abd30585139def91cadb93cc8dd5dda977de2497294192856c22a6da`，索引与provenance SHA也一致。该临时验证目录已删除，服务使用原3090保留的等价STD目录。
