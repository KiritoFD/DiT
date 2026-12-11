# 文档与账本检查

本页只记录可重复的结构检查，不代表科学结论、模型身份、数据质量或外部服务已通过独立验收。

## 当前仓库内检查

- 三张规范CSV必须可由CSV读取器解析，主表ID唯一、来源引用可定位；重新构建后从实际文件计数，避免使用历史README里的静态行数。
- 方法文档的相对链接应指向存在的文件。仓库同时保留大量历史快照，路径存在不代表内容仍是当前事实；模型与服务状态以各自最新身份和时间戳证据为准。
- 图片图录是路径/文件元数据索引，不等于语义去重、完整性校验或研究内容迁移。生成器为[`build_document_catalog.py`](evidence/scripts/build_document_catalog.py)，会重写 `docs/archive/catalog.csv` 与 `image_inventory.json`，仅在文档/媒体清理结束后按其源码中的路径范围重建。

## 复核命令

从仓库根目录检查账本行数：

```powershell
(Import-Csv docs/method/experiment_ledger.csv).Count
(Import-Csv docs/method/source_links.csv).Count
(Import-Csv docs/method/evaluation_observations.csv).Count
```

双机在线服务的当前事实和真实生成证据见[部署文档](../deployment/README.md)与[运维进度](../transition_3090/progress.md)。数据副本验收见[UNIFIED_RAW备份记录](../deployment/data_backup.md)；这些属于独立工作流，不由本页的文档检查代替。
