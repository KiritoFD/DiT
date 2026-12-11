# 归档与证据索引

本目录含历史资料、旧路线与仓库级检索索引。它不是当前项目文档的规范入口，也不表示所有历史内容都应长期保留。当前方法结论见[方法库](../method/README.md)，实验记录见[实验台账](../method/experiments.md)，运行状态见[部署文档](../deployment/README.md)和[维护台账](../maintenance/README.md)。

## 内容

- `legacy_reports/`、`phase_919/`、`phase_922/`、`system_notes/`、`20261005_slim/`：历史报告、阶段记录与旧系统资料。重要结论应以方法库和实验台账为准，原始证据仍通过各实验的来源路径追溯。
- `txt_reports/`：旧文本报告。
- `data_aug_log.md`、`remote_ops.md`、`repo_map_legacy.md`：历史数据增强记录、远程操作说明和旧仓库地图；它们不是当前运维规范。
- `session-*.md`：会话记录，保留当时讨论上下文，不代表已执行或当前有效的建议。
- `catalog.csv`：按文件路径、类型、分类、规范入口及SHA记录的文档快照。精确SHA重复只表示字节相同，不能单独证明语义重复或可删除。
- `image_inventory.json`：限定目录内的图片路径、用途提示、尺寸、字节数和SHA快照；用途类别由路径推断，不评价图像质量，也不替代样本来源记录。

这些目录仍位于原路径；归档索引本身不证明资产已迁移、已备份或可删除。需清理旧资产时，按其实际引用、来源、复现方式和研究价值逐批核实，并将结果登记到[清理清单](../maintenance/cleanup_manifest.csv)。

## 重建索引

文档和图片索引由仓库脚本生成。文件树变动后，应在清理批次完成时重建，并检查引用目标与缺失路径：

```powershell
python docs/method/evidence/scripts/build_document_catalog.py
```

不要从历史计数推断当前仓库规模；`catalog.csv` 与 `image_inventory.json` 只反映各自最近一次生成时的文件树。
