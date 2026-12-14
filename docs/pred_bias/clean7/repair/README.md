# clean7 配对 50K 的断笔诊断

[对照图](compare.png) · [CFG 1.5 与 CV3](cfg1.5_cv3.png) · [CFG 2 与 CV3](cfg2_cv3.png) · [全部指标](scores.csv)

笔画修复 poster（CPU BF16、同噪声、CFG1、Heun50，8 字×3 槽，宋徽宗楷/王羲之行/米芾行）：[父点 vs R0 5K](R0_5000_cpu_compare.png) · [父点 vs R0 vs R1 5K](R0_R1_5000_cpu_compare.png)。整体接近父点，尚无证据宣称断笔或毛刺改善，见[实验记录](../../../experiments/STROKE_REPAIR_20261213.md)。

VAE 转置修正后的20字 round-trip：[对照图](vae_roundtrip_corrected.png)，Ink-IoU 0.9781 / SSIM 0.9869；此前 0.1137 的 Ink-IoU 是额外 H/W 转置造成，不能据此决定重训 VAE。

4090，50K EMA，20 字 × 8 槽，Heun 50 步，每字沿用 121201 起的固定噪声。单字参考来自训练清单第一张匹配图。CFG 仅调书家分支，保留 STD 和书体。四档合批使用 FP32 合成速度，原 poster 单独采样，因此扫参的 CFG 1 与原版有数值差异。平均连通块分别为 4.244 和 4.313。

原图 256² 灰度小于 128 为墨。cc 为八邻域连通块，large 至少 32 像素，specks 至多 6 像素，fragments 是面积小于 max(4,0.005×墨量) 的组件占总墨量百分比。endpoints 为骨架八邻域端点，holes 统计至少 20 像素的白洞，ink 为墨占百分比，cosine 为 320 维布局余弦。所有指标逐图平均。合法的点、飞白和粗糙边缘也会影响这些数字。

原始参考与训练潜变量解码的平均连通块 3.2875、3.2938，说明编码解码对这批真实图的影响小。原输出只去极小孤立块和边线后降至 3.60，说明碎屑贡献明显。参考图中欧阳询“書、其、水”和米芾“後”有细线，训练数据仍需检查边框。欧阳询“可”在 CFG 1.5 下口部更完整，王羲之“水”内部多出的竖线仍在。没有证据把全部断笔归于某一种训练损失。

CV3 先剔除极小连通块和靠边孤立细线，再做 3×3 椭圆灰度闭运算。边框规则依据本面板调试，不能视为独立验证。CFG 1.5 + CV3 的平均大块数 3.00，接近参考 2.98，CFG 2 的布局分数更高但“後”有局部缺笔。CV9 单用在原输出上大块降至 2.52，有粘笔风险。小点仍可能误删，保留原图，不改部署和训练。

从仓库根目录运行 python -m tools.pred_bias.clean7.render clean7_pair 50000，再用相同模块前缀依次运行 guidance、roundtrip。将 runs/clean7_posters/clean7_pair_50000 下结果放到本地同路径，执行 diagnose、repair_panel。单图调用 cleanup.clean(gray, 3)。
