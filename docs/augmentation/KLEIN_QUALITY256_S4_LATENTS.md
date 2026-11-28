# Klein 256 增强数据与 S4 latent

## 图片生成

Top8 训练集全部 **16,228 张**各生成一次，已完成。模型为 FLUX.2 Klein 4B 蒸馏版，直接输出256×256，4步、guidance=1、seed=90，双卡各batch64。输入原始GT转RGB，不预先二值化；书家只记录为元数据，不输入姓名或STD。

生成图仍是候选，未逐张人工筛选，未替换现有S4训练配置。

## Prompt

下列汉字、书体按每张图的标签替换，实际完整文本保存在jobs.json：

> 请参考输入图像，创作一幅图像质量更好的中国传统毛笔书法作品。  
> 图像中的汉字是「{character}」，书体为「{script}书」。以原图为字形和书写风格依据，保持汉字正确、偏旁结构和必要的笔画连接关系，保留原作品的结体特点、运笔习惯和书法韵味。在此基础上进行图像质量优化，锐化和噪点去除：允许笔画细节如飞白噪点与原图有所不同但不要改变字的结构，结果应当比原图更自然、更协调、更有表现力,减少破碎。画面只包含一个完整汉字，黑色墨迹、纯白背景，构图居中，留白自然，保留真实毛笔书写的质感。

## 96服务器位置

项目根目录：`/root/Workspace/xy/DiT`。以下均相对项目根目录：

| 内容 | 路径 |
|---|---|
| 16,228张生成图，img_id.png | `assets/klein_quality256_capacity/train256/` |
| 固定GT与完整Prompt清单 | `assets/klein_quality256_capacity/jobs.json` |
| 逐图生成元数据 | `assets/klein_quality256_capacity/metadata/` |
| 增强CSV，保持原ID与行序 | `assets/klein_quality256_capacity/train_enhanced.csv` |
| S4 latent shards及PROVENANCE | `assets/klein_quality256_capacity/latents_s4/` |
| 编码完成标记 | `assets/klein_quality256_capacity/ENCODE_DONE.json` |
| 编码日志 | `logs/encode_enhanced_s4.log` |

## S4编码契约

复用原S4的sd-vae-ft-ema encoder（AutoencoderKL），256 RGB归一化到[-1,1]，取posterior.mode()。不使用Moss/Flux VAE，不额外二值化生成图。

保持现有S4 checkpoint的latent坐标系，不重新拟合增强数据的缩放参数：

`z_stored = (posterior.mode() - 1.227033472576295) * 0.17382337054525954`

解码逆变换为`vae.decode(z_stored / SF + SHIFT)`。SF/SHIFT继承`assets/new8_20261115/latents_binary/PROVENANCE.json`。

预期16,228行、4个shard，每图float16 [4,32,32]；实际完成以ENCODE_DONE.json和PROVENANCE.json为准。

编码已完成：16,228/16,228行，4个shard，约128 MiB，耗时88.86秒。已校验ID唯一、顺序与增强CSV一致、全部latent有限，形状为[16228,4,32,32]。


## 2026-11-22 本地抢救备份

96计划关闭，用户明确要求拉回训练数据。本地 `G:/GitHub/DiT/assets/klein_quality256_capacity` 已保存全量16,228张train256 PNG、jobs.json完整prompt、16,228份metadata、train_enhanced.csv和4个latents_s4分片。全部PNG通过PIL完整性验证；图片ID、jobs和latent ID集合完全一致，latent均为有限值。记录见LOCAL_RESCUE_VERIFIED.json。

原始S4 VAE和训练代码保存在 `assets/remote96_rescue_20261122/support`，避免覆盖本地代码。S4原版VAE与Moss VAE不同，保持原编码契约；未把Moss latent当作S4 latent使用。宋徽宗/怀素的训练、验证CSV及latent子集也备份在support中。

S10 P2现已补齐在 `experiments/s10_cali_bw/checkpoints/p2_final.pt`，85,344,425字节，stage=p2、update=12000，包含state_dict/post_quant_conv/ema_state_dict/config；torch mmap加载成功。

其余训练数据备份状态见 `assets/remote96_rescue_20261122/status.json`。
