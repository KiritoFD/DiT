# 早期实验编年史入口

此路径保留作为历史文档链接的兼容入口。旧版长篇纪元叙事中含跨协议拼接和过强因果/推广表述，已由方法史与规范台账取代。完整的499行登记和870个曲线点仍原样保存在CSV中，见[实验索引](../experiments/README.md)。

## 按问题阅读实验演进

- **DiT/DDPM到Flow Matching**：项目早期先验证字符表、writer条件与像素/latent生成，随后在8月即出现latent Flow Matching实验。阅读[研究历史](../method/research/history.md)中2026-08、2026-09章节；逐项身份以[499行原始登记](../experiments/all_runs_20261005.csv)、[870点曲线](../experiments/all_runs_curves_20261005.csv)、[规范experiment ledger](../method/experiment_ledger.csv)及[source links](../method/source_links.csv)为准。
- **开集字形和STD空间条件**：STD提供可变字几何条件，但不保证模型忠实响应。阅读[条件系统](../method/models/conditioning.md)、[DiT演进](../method/models/dit.md)与[指标/身份边界](../method/research/evaluation.md)。旧v10/v13/v14样例须保留各自Seen/Strict协议，不能拼为同条件排行榜。
- **模型容量、注入和结构路线**：v10–v23历经cross-attention、AdaLN、全局池化、REPA与早期SkelNet。总结与误读更正在[研究历史](../method/research/history.md)；S/J控制矩阵与U-Net结论见[U-Net](../method/models/unet.md)。
- **数据、VAE与实验归因**：cleaning、Moyi数据代际和VAE latent合同不等价。阅读[数据方法论](../method/data.md)、[VAE/Decoder](../method/models/vae.md)。
- **Top8 S4及12月后训练**：主线从full-clean@100k分叉support sampling、foreground、std_envelope/pair与专项臂。已核实结果、失败、未启动和边界统一见[实验状态与结果](../method/research/results.md)、[实验台账](../method/experiments.md)和[逐run表](../method/experiment_ledger.csv)。pair110只是复用eval200上的开发参考，并非独立测试胜者。

## 代表性图像

![历史严格字符集合样例](imgs/historical_strict_common_poster.webp)

这张历史poster用于定位旧协议下的样例，不把不同时期模型视为同一评测。跨阶段poster见[图示说明](08_milestone_evolution_summary.md)，其统一重评的适配器、噪声与十字样本合同仍应查看对应源记录，不能单凭图中排序推断风格泛化。

## 旧编年史的范围限制

旧文中“彻底解决开集”“全面击溃基线”“绝对正确方向”“八大死胡同”等措辞没有一个统一匹配矩阵支撑。可重复的结论必须绑定具体run、父checkpoint、data/latent/VAE合同、step、seed、设备、eval行序与指标实现；这些字段缺失时沿用ledger的`PARTIAL`或`UNKNOWN`，不由旧叙事补全。

历史指标的正确来源是原始CSV/JSON和逐run文件，不在本页复制指标大表。原始证据与方法结论互有链接，本页不产生另一套实验数字副本。
