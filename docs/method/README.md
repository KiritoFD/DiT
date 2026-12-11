# 书法生成方法与证据

本目录按研究问题整理方法结论，原始配置、逐样本结果和运行身份仍以链接的文件为准。结论必须绑定数据版本、checkpoint、VAE、采样合同和评测协议；复用开发集上的改进不能称为独立泛化。

## 当前主线

Top8生成器以64×64 STD/STD-soft、Writer和Script为条件，在SD-VAE的4×32×32 latent上训练CNN U-Net Flow Matching，Heun采样后解码为256×256灰度书法图。早期DiT/DDPM、Top10矩阵和当前Top8不是同一个模型的不同版本；其对照缺少完全匹配的数据、规模、曝光和评测设计。[U-Net结构](models/unet.md) · [DiT历史](models/dit.md) · [VAE与解码](models/vae.md)

运行时须按具体模型读取灰度极性、VAE scale/shift、posterior mode/sample、remap、采样器和值域。部署当前事实见[服务手册](../deployment/README.md)；这里记录研究方法，不替代在线状态。

## 可支持的研究结论

| 主题 | 观察 | 适用范围 |
|---|---|---|
| 数据覆盖 | full-clean为124,486行、9个Writer×Script槽、15,499个精确字格，其中5,179格为单例；支持不等于作品多样性。 | 标签、来源与清洗限制见[数据方法](data.md)。 |
| 条件结构 | Top10 S1仅把全局Writer调制换为空间调制时，SSIM/LPIPS变差；S4增加局部Writer表示后恢复部分折中。 | 单seed、val100；S4对S0多个配对区间跨零，不是全面胜者。[U-Net结果](models/unet.md) |
| 数据适配 | pair110@110k在复用eval200上是当前开发参考；两轮Qwen目标mix50未在宋徽宗楷9例上整体优于pair110。 | eval200已参与开发、无第二seed；不能视为独立测试冠军。[结果与数值](research/results.md) |
| 前景目标 | α2/α0.5提高Ink-IoU或骨架读数，但未通过像素/感知质量保护门；clean57k也有细化或破碎的tradeoff。 | 仅约束已测配方；不否定所有结构损失。[目标定义](research/objectives.md) |
| Qwen面积匹配 | 相raw-topology臂，Kai9 Ink-IoU `.2507→.2759`、soft-ink `.7197→.9112`、Frag `2.537→1.524`；相pair110仍有SSIM/Ink-IoU较低、LPIPS较高。 | Frag变低或墨量更近1不能单独证明拓扑/审美修复；无独立holdout。[结果页](research/results.md) |
| 表征与解码 | VAE round-trip好不保证生成latent拓扑正确；K latent oracle与Decoder测试支持分段检查模型latent和渲染器。 | 不把VAE替换或decoder联训的联合变化归因于单一因素。[VAE](models/vae.md) |

## 使用顺序

1. [数据](data.md)：许可、版本身份、支持度、清洗和质量未知。
2. [模型](models/dit.md)、[U-Net](models/unet.md)、[条件](models/conditioning.md)、[VAE](models/vae.md)与[容量/计算](models/capacity_and_compute.md)：结构、注入和资源合同。
3. [训练与恢复](training/training.md)、[预训练与迁移](training/pretrain.md)、[目标函数](research/objectives.md)：配方、初始化、监督和已知失败。
4. [评测协议](research/evaluation.md)与[综合结果](research/results.md)：指标实现、复用面板和推断边界。
5. [历史](research/history.md)、[未来方向](research/future_directions.md)与[实验台账](experiments.md)：路线变化、状态、来源映射和证据入口。

规范身份/来源/观察表为[`experiment_ledger.csv`](experiment_ledger.csv)、[`source_links.csv`](source_links.csv)、[`evaluation_observations.csv`](evaluation_observations.csv)。三者粒度不同，行数不可相加为完成实验数。典型视觉结果与出处在[图录](figures/README.md)；原始审计/构建材料在[证据目录](evidence/README.md)。

## 证据与解释规则

- `COMPLETED`、`PARTIAL`、`FAILED`、`ABORTED`、`SMOKE_PROFILE`、`PLANNED`、`QUEUED`、`RUNNING`和`NOT_STARTED`必须由相应completion、日志、配置或评测证据支撑；旧状态快照不表示当前仍运行。
- 复用eval200上的成对bootstrap只估计该开发面板的字符重抽样波动，不包含训练seed、来源作品或扫描差异。
- Frag下降可能来自漏笔或错误粘连；Ink-IoU、SSIM、OCR和Writer AUC均不能替代逐字检查与盲读审美评估。
- 未知值应保持`UNKNOWN`并指出缺少的证据；配置、计划、短名和报告不能替代checkpoint身份与实际运行合同。

原始数据和结果文件不由总结覆盖；发现冲突时保留各自来源及适用范围。全仓文档分类见[archive索引](../archive/README.md)，文档结构检查见[验证记录](validation.md)。
