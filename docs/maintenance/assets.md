# 资产地图与保护分级

资产路径和清理状态持续更新；本图仅描述当前部署保护项及保留理由。可用空间和历史批次实测见[清理记录](cleanup.md)，不要把下面的旧日期快照当作当前容量。

## 4090在线与重要资产

项目最终保留的推理资产为full100、Qwen-area115k、pair110三个checkpoint、stock `pretrained_models/sd-vae-ft-ema`及 `assets/serving/std_bbox64_8105_v1`。pair110为历史部署合同中的默认模型；当前运行状态未检查。

| 资产 | 路径（4090 checkout相对路径） | bytes或目录大小 | 级别与原因 |
|---|---|---:|---|
| full100在线模型 | `assets/flux-full/runs/S4_top8_flux_full_100k/checkpoints/0100000.pt` | 1,851,288,137 | P0，在线切换/回滚模型 |
| Qwen-area115k在线模型 | `assets/flux-full/runs/S4_top8_flux_full_posttrain_1206_hz_qwen_area_matched_mix50/checkpoints/0115000.pt` | 1,851,282,428 | P0，在线切换模型及研究对照 |
| pair110在线模型 | `assets/flux-full/runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt` | 1,851,288,892 | P0，在线默认模型 |
| stock VAE | `pretrained_models/sd-vae-ft-ema` | checkpoint内路径与scale/shift合同 | P0，三模型在线共用decoder |
| 完整推理STD | `assets/serving/std_bbox64_8105_v1` | 44,320,986 | P0，当前在线推理的字符几何库 |
| 历史模型/输出 | 旧 full-clean50k、Binary30k、pixel partial及其它评测模型 | — | 已按用户指令删除，关键结论见closeout和method结果文档 |

三份checkpoint的SHA身份见[模型记录](../deployment/models.md)。最终磁盘检查确认三份指定checkpoint仍在；其余历史weight已按完成项目策略清理。STD来源见`assets/serving/std_bbox64_8105_v1/provenance.json`。

Workspace还包含WEAVE/ShanShui等其它项目；按用户要求它们未被触碰。3090 Qwen FreeToken及四个已完成CPU watcher按用户授权停止，恢复profile和结果路径见[deployment/recovery](../deployment/recovery.md)及[service](../deployment/service.md)；仅结果、status和锁文件保留。

## 唯一DiT工作区

`/root/Workspace/DiT`是Workspace顶层唯一DiT相关目录。clean_v5的124,486张输出训练图、124,486张原始训练图及CSV/metadata位于`data/clean_v5_20261128`；`assets/flux-full/train256`软链接已指向该训练图集，链接读取计数为124,486。WikiArt v35的5,000张训练子集位于`data/wikiart_v35_train512`。legacy S5、ChipDiff、旧DiT checkout与历史 closeout 中间结果已删除。
- `BACKUP_v68_base`旧快照约41GB，旧说明称 `cp -al`，抽查存在`nlink=1`样本；未证明为零额外占用的硬链接副本，按独立备份保护，不能按旧目录说明推断可回收空间。

上述pid、session和cwd均为采样事实。本轮不复核运行argv/cwd/监听；服务状态按历史文档读取，不作当前健康声明。

2026-12-10最终合并：clean_v5训练输入已集中到唯一`/root/Workspace/DiT/data/clean_v5_20261128`，旧分散目录删除；`assets/flux-full/train256`链接到新训练图片集。另有WikiArt v35 5,000张训练子集位于`data/wikiart_v35_train512`。

以上是外部恢复依赖，不是S4当前模型组成。进程和公网事实均为采样快照；清理前重查完整argv、cwd、子进程和监听。任何需迁移或退役旧包的操作先确认旧服务维护者及恢复需求。

## 4090磁盘快照

| 范围 | 最新已核采样（2026-12-10） |
|---|---|
| `/root/Workspace` 文件系统 | 最新核对时间约20:20 (+08)：容量3,779,302,944,768B、used2,573,581,135,872B、available1,013,667,237,888B（72%）。当时`/root/Workspace/DiT` allocated16,476,000,256B；共享文件系统使用量只作终态快照，不归因到单一清理批次。 |
| `/root/Workspace/DiT/assets/flux-full` | 最终采样7,656,583,168B allocated；仅保留训练CSV、clean_v2_57k、共享latent、area/topology训练输入、train256链接和三个指定checkpoint。runs为5,553,946,624B，仅含三个服务checkpoint目录。 |
| `/root/Workspace/xy/DiT` | 已删除；逐条记录见cleanup manifest。 |
| `/root/Workspace/xy` | DiT相关旧子树均已清除或由用户授权删除；WEAVE/ShanShui等其它项目不在本次范围。当前Workspace最终盘面见progress。 |
| 已检查checkpoint家族 | 其它后训练run、103k/106k/110k与VAE9k均按完成项目默认删除；当前runs目录仅三份指定服务checkpoint |

各清理批次的逻辑字节、allocated blocks及紧邻窗口df变化见[清理报告](cleanup.md)。不同时间/并发窗口不可相减推算单批释放量。

## 4090→3090书法数据迁移

源端审计在4090 `/root/Workspace/xy/UNIFIED_RAW` 找到clean manifest 393,486行，原始四源manifest 412,169行。SHA-256精确去重得到341,606张unique PNG，逻辑大小5,762,419,527 bytes。source audit另验证metadata中11个SHA字段。以上数字来自源端分片审计，不代表3090副本已经完整。

目标目录为3090 `/root/Workspace/calligraphy_backup/UNIFIED_RAW`，由4090直接推送3090，未经本地或第三方中转。全量唯一PNG逐文件SHA/size、source alias覆盖、raw manifest及11项metadata SHA均已核验通过；clean行393,486映射至341,606张SHA唯一PNG，唯一PNG文件内容逻辑字节合计5,762,419,527B。逐文件等价验收以 [正式备份记录](../deployment/data_backup.md) 为准；其它包/历史源不因clean行数相同而推断已覆盖。

## 两个1205 checkpoint家族

`S4_top8_flux_full_posttrain_1205_std_envelope`与`_pair`是历史训练臂；其完整checkpoint序列、106k诊断权重和其它中间点已在完成项目收尾中删除。pair110@110k是当前服务模型。历史评测结论仍见方法结果文档，不能据此宣称历史权重仍可复算。

历史1205臂的checkpoint和诊断处置记录于[manifest](cleanup_manifest.csv)；当前仅三份服务checkpoint保留。

## 3090已知部署资产

3090精简checkout保留原样。新建的`/root/Workspace/DiT-serving-S4`已部署服务源码、三checkpoint、stock VAE、serving STD与独立venv。Qwen和四个已完成CPU评测watcher已停止，评测结果文件保留。最终服务/Cloudflare生成验收状态见[部署文档](../deployment/README.md)。

## 已完成项目清理口径

旧`xy/DiT`与其历史closeout二进制已删除。唯一Workspace DiT根是`/root/Workspace/DiT`；`flux-full`目前只保留训练数据CSV、clean_v5/train256链接、clean57k、共享latents、Qwen area/topology训练资产及三个指定服务checkpoint。其他训练结束后的权重、eval目录、optional VAE9k、S5旧bundle已经清除。各删除批次与用户授权范围记录于唯一cleanup manifest。D1c@1000权重仍是已知误删，评测数值和事故说明转存于`docs/method/research/closeout_assets_20261210.md`与方法结果文档；旧图像目录已随二进制中间结果清除。
- `_parts_clean_full`、`_parts_hcsu_orig`、`_parts_mccd_orig`为分片清单完整的备份组；clean_full逻辑分片6,514,934,324B、MCCD原始分片13,271,253,872B、HCSU原始分片12,841,399,271B。对应J盘接收端当前不可验证；3090 UNIFIED_RAW合同和原始包不同，不能证明分片已被替代，继续保留。
- HCSU整树已直传3090并从4090移除；3dtex按用户指令不保留备份。两者的历史数据语义和范围说明留在清理manifest。
- 其他Workspace项目不属于DiT收敛范围，本轮未改动。
- 用户最新限定禁止本轮查询任何运行状态；旧服务和GPU状态按历史采样理解。
- 已完成DiT中间资产清理；新一轮训练需要时从保留训练输入、配置文档或上游公开来源重新建立。

清理按用户最新指令采用已完成项目默认删除、训练数据保留。WEAVE、ShanShui等其他Workspace项目不属于DiT范围，本轮未改动。
