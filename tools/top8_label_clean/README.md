# Top8 标签交集筛选

当前执行标准：原始导出标签与读光 OCR 一致，再补 PP-OCRv5 独立复核。只处理新增数据中读光已匹配的 162,111 张。原始标签取先前读光 CSV 中的 `labels`，不把之后的双 OCR 改标反过来当成原标正确；原标是多候选数组时，只接受模型输出逐字命中数组中的一个候选。简繁不转换。

三个统计口径：

- `exact_gray`：原标命中读光输出，且 PP 灰度视图完整 CTC 输出等于同一单字；无置信度门槛。
- `exact_both`：在上条基础上，PP 二值视图也完全相同。
- `strict_high_confidence`：两视图都相同，读光置信度≥0.9、top1-top2≥0.5，PP 两视图置信度均≥0.9。置信度未校准，此条件只用于筛选。

`triple_filter.py` 使用原模型的两个最终归约输出（ArgMax、ReduceMax）减少回传数据。网络权重和输入预处理未改变，首批4个视图与原ONNX对比，argmax逐位一致，置信度最大绝对差约1.2e-7。工作批量128张（256视图）；256张批量显存不足，失败运行没有写入有效结果。模型输出适配文件保存在远端 `jdj/ocr_secondary/assets/pp_compact.onnx`。

`finalize.py` 要求完整评测完成后才写正式清单：按实际识别字符写当前标签；原图、img_id、latent 缓存不变。高置信候选再隔离同源图片跨书家冲突、红色印章候选、缺少精确字符/书体STD的样本。原16,228张基础集单独保存，不能称为通过本轮三方一致。

启动环境沿用现有 `/root/Workspace/jdj/ocr_secondary/env`，未改任何 Torch 版本。训练和自动评测均停止；只运行标签筛选。最后完整训练 checkpoint 为17,500步，`.done`大小及SHA-256已核验。18.9k附近停止时误终止DataLoader导致异常，未生成新的完整checkpoint。

`audit.py`、`ocr.py` 是收紧范围前的广泛清洗准备：实际训练图的读光OCR处理到129,024/322,342后停止；这些结果不计作第二种独立OCR。

后台产物：`/root/Workspace/DiT/assets/top8_triple_agree_20261127/`。进度见 `status.json`，逐图结果见 `pp_predictions.csv`；完成后运行 `finalize.py --output <目录>`。协议和当前标签清单保留在输出目录，不自动启动训练。
