# 机制边界：数学复核与未来实验入口

本页保留几项曾容易过度解释的机制提案之判定。规范目标推导见[method/research/objectives.md](../method/research/objectives.md)；实施结果与统一证据状态见[method/research/results.md](../method/research/results.md)。本页不是当前部署或运行状态来源。

## 机制边界

1. **条件FM均值不意味着ODE必到latent质心。** 对固定查询$Q=(z_t,t,G,S,W)$，平方风险解是$v^*(Q)=E[\epsilon-z_0\mid Q]$。条件端点多模态可能令某些平均速度削弱模式偏好，但中间$z_t$仍含端点信息，最优场随位置变化；不能推出最终ODE样本等于多个$z_0$的算术均值，也不能推出均值latent必解码为断笔。latent平均解码实验只描述该点。

2. **目标相关空间权重会改变条件风险。** 若$W=W(X,Q)$由GT图像派生，风险最优场为$E[W(X)U\mid Q]/E[W(X)\mid Q]$，一般不等于未加权$E[U\mid Q]$；权重与目标速度相关时可以改变目标方向及模式权重。只有条件内确定的$W(Q)$才能从理想点风险中约掉。前景alpha实测的tradeoff见[结果页](../method/research/results.md)。

3. **同噪声跨Writer速度差不是书家因果效应。** 在$t=1$共享噪声时，目标速度差等于latent端点差，但端点同时改变书写、合法异体、来源、纸张和扫描。要考察Writer条件，应固定相同$z_t,t,G,S$只交换Writer，并使用多作品来源留出。

4. **OT端点配对不保证路径不交叉。** 降低某个耦合代价不等于保证全时间动力学无交叉；若依赖cell内真实端点，应明确训练noise边缘、采样和推理分布匹配，再做同预算验证。

5. **Warp、4D微形态条件、动态STD未被验证。** 位移场可能折叠或裁切，平滑正则不保证拓扑；从训练样本派生的形态统计可能泄露内容或形成错误先验。未经独立检验不能作为当前模型失败根因或已验证修复。

## 下一步实验门槛

先校验难字的CSV/img_id/Unicode、作品来源、latent、STD、Writer/Script映射和VAE坐标。随后可固定同一$z_t,t,G,S$做Writer/STD反事实前向；只有条件映射正确且端点可解码后，再做多噪声、独立字/来源留出及第二seed短实验。任何一次只改变一种主要变量，并同时检查字形案例、容差骨架、墨量、像素指标和条件响应；不可用Frag或Ink-IoU单独验收。

逐run证据与建议入口：[条件FM时间轴](../math/01_CONDITIONAL_FLOW_AND_TIME.md)、[Writer可辨识性](../math/02_WRITER_INFORMATION_AND_IDENTIFIABILITY.md)、[Decoder与辅助目标](../math/03_LATENT_DECODER_AND_OBJECTIVES.md)、[指标/评测协议](../method/research/evaluation.md)。
