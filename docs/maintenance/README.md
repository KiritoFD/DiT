# 资产维护入口

本目录记录项目资产范围、当前保护项和逐项清理决策。大文件操作前先看 [清理报告](cleanup.md) 与 [cleanup manifest](cleanup_manifest.csv)。清单状态为 `PENDING_RECHECK`、`UNKNOWN` 或 `RETAIN` 的条目不得据此删除。

## 文件

- [资产地图与分级](assets.md) 汇总4090当前检查范围、两机部署资产和保护边界。
- [清理范围与实测](cleanup.md) 记录磁盘基线、候选数量、证据和未完成核查。
- [逐项manifest](cleanup_manifest.csv) 列出checkpoint候选、保护资产与尚未盘清的资产范围。

## 当前状态

DiT完成项目资产摘要见[实验结果](../method/research/results.md)与[实验台账](../method/experiments.md)；具体删除范围和事故记录以唯一[cleanup manifest](cleanup_manifest.csv)为准。Workspace最新状态见唯一总账[progress](../transition_3090/progress.md)；4090运行状态本轮未检查。

两个`std_envelope`运行目录中的101k至110k历史权重随完成项目结果统一清理；三份指定服务checkpoint保留。核心模型结论移入研究方法文档。D1c@1000 checkpoint曾被误删，且其N=100中心评测不可复算；其勘误单独保留。另有两起需保留的边界事故：D1c@1000 checkpoint曾漏掉中央评测引用而误删，原权重未恢复；DiT_old v34 checkpoint序列也曾被误删，之后从backup恢复、核对SHA，最终随已完成旧项目获授权清理。runs_5050曾在整树清理中短暂消失，后来从临时3090副本恢复并核验，最终按用户完成项目默认删除。各自细节在manifest对应记录。后续所有删除批次先读取manifest中的父目录及子树RETAIN条目。D1c@1000中央评测权重与DiT_old v34十权重是两个独立incident，不可合并或相互替代。
