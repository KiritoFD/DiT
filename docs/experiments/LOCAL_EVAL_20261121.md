# 96评测资产下载及本地评测

本地目录：`G:/GitHub/DiT/assets/remote96_eval_20261121`。

用户将下载范围缩为全部eval图及最好一两个ckpt；实际只下载以下两个原始完整native checkpoint，未下载其他13份权重：

|权重|选择依据|精确字节|检查|
|---|---|---:|---|
|checkpoints/flux_w6_0750.pt|全8人LPIPS最低0.374394|1851307497|ZIP结构、mmap加载、writer6/global20750/raw及EMA各365项|
|checkpoints/flux_w6_1000.pt|全8人SSIM最高0.567044|1851307497|ZIP结构、mmap加载、writer6/global21000/raw及EMA各365项|

图片/报告包142908726字节，两份权重合计3702614994字节，总下载3845523720字节。原始权重保留模型、EMA、优化器和随机状态，没有抽取或改写权重。

- `eval/samples`：15×200张预测，共3000张。
- `eval/gt_raw`、`eval/gt_binary`：各200张。
- `image_index_local.csv`：3000条本机绝对路径及字符/书家/书体映射；`image_index.csv`保留相对路径。
- `reports`：完整SSIM、LPIPS、手工T2及其协议明细。
- `selected_manifest.json`记录实际下载范围，`download_status.json`为完成状态，`images_verified.json`为图片数量校验。

图片archive完整读取并校验解包路径；所有3000张预测已成功供后续DINO读取。大文件按原始大小、SSH传输及ZIP结构检查，不重新计算大文件哈希。

## 本地DINO-S评测已完成

入口`tools/ocr_style_eval/dino_local.py`，原本机权重`pretrained_models/dinov2_vits14_pretrain.safetensors`；不是用远端DINO-B/L替代。沿用历史HF配置224、位置编码bicubic缩至16×16、256输入/ImageNet归一化、FP32 CLS特征、留字5折、Ridge λ=.01。

本机4070 Laptop，单进程显存分配限制20%，15个checkpoint×200张全部完成，结果在`local_dino_style/{DINO_REPORT.md,results.json,summary.csv}`，含各书家补充GT固定探针结果。

二值GT Ridge参考34.99%，原GT参考32.49%，表明该特征探针对当前8人仍有明显识别局限。必须区分“生成类别可分”与“真实作者身份一致”，不能用单个探针给最终审美/草法结论。

## 历史专用单字OCR已完成

从4090恢复历史读光 ConvNextViT 单字模型 `assets/p125_20261030/ocr/duguang_ft_ext.pt`、原字表和模型代码，本地保存在 `ocr_assets/duguang_singlechar`。入口 `tools/ocr_style_eval/duguang_eval.py`，strict加载，沿用历史灰度高度32/bicubic/[-1,1]/最大原logit时间步协议；FP32、batch16。

全部15×200预测及原图/二值GT各200，共3400条完成，按img_id核验唯一配对。字表覆盖181/200；19张字表外样本排除并记录。GT原图Top1 68.51%，二值GT 67.40%；怀素GT仅4.35%，不宜凭此指标判断其草法改善。

结果 `local_ocr_duguang/OCR_REPORT.md`，包含15个变体的整体及分8书家Top1/Top5、GT校准、GT可识别122图子集。宋徽宗分支750/1000步整体Top1并列54.14%，750步Top5最高62.43%。RapidOCR是此前错误选择，其运行已停止，分数不纳入正式结果。
