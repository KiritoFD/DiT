# 书法条件生成：数学与可检验命题

本目录整理2026-10形成的条件Flow Matching、Writer可辨识性、VAE/Decoder、训练目标与统计推导。各页区分数学恒等式、机制假说和项目测量；研究结论及训练建议的当前规范入口是[方法知识库](../method/README.md)。

## 阅读顺序

| 文档 | 主题 |
|---|---|
| [理论修订账本](00_THEORY_REVISION_LEDGER.md) | 过强旧结论、实际反例、现阶段允许的表述和需要的新证据。建议先读。 |
| [条件Flow Matching与时间轴](01_CONDITIONAL_FLOW_AND_TIME.md) | 平方风险下的Bayes最优速度、Writer条件信息、FM时间端点和SDE/ODE关系。 |
| [Writer信息与可辨识性](02_WRITER_INFORMATION_AND_IDENTIFIABILITY.md) | DINO特征、来源混杂、表示容量及Writer-swap诊断。 |
| [Latent、Decoder与辅助目标](03_LATENT_DECODER_AND_OBJECTIVES.md) | VAE映射、图像域loss、结构监督和多通道目标的梯度路径。 |
| [迁移曝光与统计](04_TRANSFER_EXPOSURE_AND_STATISTICS.md) | 等目标曝光/等算力、配对比较、bootstrap与参考统计。 |
| [预测与证伪实验](05_PREDICTIONS_AND_FALSIFICATION.md) | 将理论命题转成低成本测量和可推翻的实验。 |

## 核心边界

- 平方损失的理想FM最优速度是条件速度目标的条件期望；这不意味着解码结果是平均图像，也不证明有限模型达到该最优场。
- 在所定义的独立高斯线性桥上，纯噪声端的同输入Writer速度差只包含条件latent均值信息。真实模型是否按Writer控制、额外信息在哪些时间点有效，必须通过同一带噪latent下的correct/wrong/null条件测量和生成样本验证。
- Writer指标可能混入作品来源、纸张和扫描差异。分类或验证得分不能单独证明因果可控性；需来源留出和同字符swap。
- VAE重建、Decoder画质、生成latent结构和书家身份是不同对象。某一项改善不推出其他项改善。
- target-derived weighting改变同一条件下的目标风险；pair sampling与DeltaV同时改变也不能解释成单一loss收益。
- 真迹—真迹相似度是特定样本与协议的参考统计，不是生成SSIM的数学上界。指标必须绑定字符、来源、VAE、seed、采样和实现版本。

项目证据详见[综合结果](../method/research/results.md)、[训练目标审计](../method/research/objectives.md)和[评测方法](../method/research/evaluation.md)。早期完整叙事见[2026-10阶段总结](../1031/README.md)，其中较新的证据与方法页应优先于旧摘要措辞。
