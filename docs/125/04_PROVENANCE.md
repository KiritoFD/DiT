# checkpoint身份、逐样本来源与复现入口

## 1205模型身份

路径相对4090 DiT checkout。checkpoint identities来自release marker和对应评测目录；没有把1.85GB模型权重复制进本地文档包。

| 点 | checkpoint | SHA256 | bytes |
|---|---|---|---:|
| parent100k | `assets/flux-full/runs/S4_top8_flux_full_100k/checkpoints/0100000.pt` | `5473c2d582e1856d36ee7ba18b939d447f35214e201527ec9714053c8352c4e0` | 1,851,288,137 |
| env103k | `assets/flux-full/runs/S4_top8_flux_full_posttrain_1205_std_envelope/checkpoints/0103000.pt` | `7dfb0d53c32ab1f65f19e22e50adcd46a722415f7ab5b7543b7536f910ec52e8` | 1,851,288,700 |
| env110k | `assets/flux-full/runs/S4_top8_flux_full_posttrain_1205_std_envelope/checkpoints/0110000.pt` | `1d8d1530dcf2ca454d22aac73915d056f9f74d49d029f0710ed18db89fc05099` | 1,851,288,700 |
| pair103k | `assets/flux-full/runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0103000.pt` | `e4f136e1866d911889dee9ded6df40ae850e46fe1bc3ab713849f86c4421ab98` | 1,851,288,892 |
| pair110k | `assets/flux-full/runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt` | `f3a27082dad814df76f5c2e9f798b7dc3e6f9dc16fc843b3544689198ea00588` | 1,851,288,892 |

1205评测共同采用`eval_test200.csv`、固定源行noise、EMA/Heun50/CFG1/batch16；全局结果与字符簇bootstrap见[规范结果](../method/research/results.md#1205-full-clean四臂完整开发面板)。CSV和身份元数据把设备标成3090，但实际运行在4090。它是开发面板，无第二seed/独立holdout。逐checkpoint引用见[`cleanup_reference_audit_20261209.md`](../archive/cleanup_reference_audit_20261209.md)及本目录资产。

## 本地poster与指标文件

`assets/`中包含五个模型点各自的Huizong评测ZIP、训练panel ZIP、逐图CSV、summary、bootstrap和两个Poster。逐字原图/生成图表在zip中。复现命令：

```bash
python docs/125/build_huizong_poster.py
```

排版仅显示缩放，不裁单字、不配准、不阈值、不更改笔画。探索性bootstrap以character为cluster重采样5,000次，不是预注册接受门。

## Clean57k、Sharp4、Qwen身份索引

- Clean57k：`assets/clean57k_eval/`保存pair110、112.5k和115k逐样本CSV、complete identity、均值和全组bootstrap；逐组均值见规范结果，完整CI和训练loss记录见[05补充](05_CLEAN57K_RESULTS_20261206.md)。
- Sharp4：`assets/sharp4_partial/*.json`把partial posters中的固定行号、img_id、字符及远端原文件路径绑定。其覆盖20字符和Kai9，不能代替N=200或完整heldout。full matched candidate panel在`docs/handover/assets/final_ckpt_eval/metrics_summary.csv`，模型身份在同目录`checkpoints_manifest.json`；原队列/样图选择见[06](06_SHARP_4ARM_QUEUE_20261206.md)。
- Qwen：`assets/qwen21_repair/summary.json`保留四提示词原文、sigma、逐图结果；`qwen21_topology_{300,full}`和`hz_qwen_stroke_align_screen`保留筛查CSV/JSON；两个mix50 Poster JSON记录逐图路径。checkpoint/config/identity/completion/eval CSV SHA均在[`latest_posttrain_20261206.json`](../method/evidence/latest_posttrain_20261206.json)。过程与图表索引见[07](07_QWEN21_REPAIR_SCREEN_20261206.md)。

## 不可混用的协议边界

- `eval200`缺王羲之/行；`乘`一行违反全局白底黑字假设，官方分数没有套用sidecar翻极性修正。
- `pair`同时改paired sampling和Δv；VAE9k是decoder override，不是新U-Net。
- Clean57k、Sharp4、raw-topology mix50、area-matched mix50各自数据和训练合同不同，图像与指标不能跨臂替代。
- 像素相似、Frag、面积校准都不是人工审美偏好或结构修复证明。
