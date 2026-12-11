# 旧DiT代码注释索引（历史快照，不作当前操作指南）

本页保存从旧DiT实现摘出的参数说明和设计注释，主要涉及CFG丢弃路由、条件融合、Deform/Skel与早期S2/S3机制。源码本体与注释仍保留在`src/model/dit.py`、`src/model/dit_conditioning.py`和`src/train/cli.py`；精确代码行为以当前源码、配置与运行身份为准。本文中的旧超参数、行号、性能推断和已完成状态均不是当前部署/训练事实。

本文件重复保存的约130行代码引用，维护成本高且无法自动随源码更新；关键有效教训已汇总到[方法知识库](../method/README.md)的[条件系统](../method/models/conditioning.md)与[DiT历史](../method/models/dit.md)。以下内容按旧源码行号保留作差异考古；因历史摘录未被当前canonical方法引用，本轮直接移除重复代码片段。

### 保留的阅读提示

- 2026-09的四路CFG mask分别表示 unconditional、glyph-only、callig-only与full；具体概率/调用分支请以当前`src/model/dit_conditioning.py`和对应配置读取。
- 早期v81注释曾记录字形encoder零输入响应膨胀的诊断；修复实现是`glyph_embedder(g)-glyph_embedder(0)`，详见当前源码与实验账本，不要用此摘录的历史行号定位。
- 旧方案里的factorized add/cat、glyph vector、S2低秩/局部调制各适用不同配置合同；不能仅按此摘录的名字断言当前网络已经启用。

## 已归档的旧源码注释（等待历史查阅）

以下原始摘录此前被版本控制与源码全文保留，可用Git历史恢复；本次把这些重复块收敛为以上要点，避免在文档中长期复制源码注释。
