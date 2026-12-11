# 实验身份、状态与来源账本

本页说明统一实验表如何读取，不把台账行数当作完成训练数量。规范运行/实验臂身份、来源关联、协议级观察分别保存在[`experiment_ledger.csv`](experiment_ledger.csv)、[`source_links.csv`](source_links.csv)、[`evaluation_observations.csv`](evaluation_observations.csv)；每行提供回链原始证据和状态依据。

## 当前CSV快照

以当前checkout逐CSV解析的行数为准：

| 文件 | 数据行 | 含义 |
|---|---:|---|
| [`experiment_ledger.csv`](experiment_ledger.csv) | 897 | run、arm、eval-only身份和未决候选；不是897个独立或完成的训练。 |
| [`source_links.csv`](source_links.csv) | 2,610 | 历史登记、配置、测点、运行证据与报告的逐项关联。 |
| [`evaluation_observations.csv`](evaluation_observations.csv) | 638 | 历史测点和近期专项的协议级结果观察。 |

这些数值是目录快照，重建后必须重新计数。CSV schema、generation rules和状态分布见[ledger audit](evidence/ledger_audit.md)。

## 来源粒度与身份规则

- 499条早期注册、344份resolved config、616个历史测点、278条异构评测、38个registry记录及36份run summary是不同来源集合，不能相加成实验数。原始登记全部保留；名称相似不构成身份相同。
- 616测点分属60条run-key×instance轨迹；39条能与旧目录实例关联，另21条保留为独立的`eval-instance`候选。评测step不能替代训练completion。
- 配置副本、报告、registry状态和checkpoint别名只作为source rows；只有明确路径、时间戳、初始化、completion或SHA可支持关联时才连接规范run。
- `source_links`当前2,610行，旧构建审计曾记2,514行；差异尚未逐行归因。需以当前CSV和其重建代码为准，不沿用旧摘要数。

## 状态判读

| 状态 | 最低含义 |
|---|---|
| `COMPLETED` | 实验合同要求的训练边界及评测均有身份匹配的完成证据；只有训练完成但必要评测缺失，记为`PARTIAL`。 |
| `PARTIAL` / `ABORTED` | 实际停止点、requested stop与最后完整checkpoint分别记录；不得因名称暗示目标步数而升级。 |
| `FAILED` | 启动或执行故障；不是模型质量负结果。 |
| `SMOKE_PROFILE` | 功能、容量或吞吐检查；不是质量实验。 |
| `PLANNED` / `QUEUED` / `NOT_STARTED` / `RUNNING` | 由封存计划、可验证队列、尚无首步证据或带时间戳的新鲜运行记录区分。旧快照不能表明当前仍在运行。 |
| `UNKNOWN` | 身份、completion、评测或设备等字段缺证；保留具体缺项，不用模型名推断。 |

典型边界包括P125 P0停止于51,323/100,000而P1从50,000桥接权重开始，A停止于43,429/45,000，P0→S4迁移仅为dry-run；Qwen topology与area-match是不同目标数据合同；decoder polish日志到9,150而非计划10k。完整数值、父子身份和其他历史实例见[结果](research/results.md)、[预训练/迁移](training/pretrain.md)及逐行CSV。

## 完成项目资产收尾（2026-12-10）

DiT项目进入完成态归档后，Workspace中只保留一个`/root/Workspace/DiT`目录。继续训练和复用的输入集中于`data/`与`assets/flux-full`中的CSV、clean_v2_57k、shared latents、area-match/topology训练表及其唯一`shard_09999`；`train256`链接到`data/clean_v5_20261128/output/train256`（124,486张清洗图）。WikiArt v35的5,000张512图训练子集位于`data/wikiart_v35_train512`。部署仅留full100@100k、Qwen-area115k和pair110@110k三份checkpoint，分别SHA `5473c2d5…2c4e0`、`20a35348…b2237`、`f3a27082…00588`；stock VAE、serving STD、代码和必要文档保留。

其余历史run checkpoint、eval生成树、VAE9k可选解码器、S5旧推理bundle、closeout二进制归档均按用户“完成项目默认删除、训练数据除外”的规则清除。历史结论不靠保留这些图片/权重来表示：V46 runs_5050@40k开发面板点值为SSIM .5351、LPIPS .3947、InkIoU .2249、MSE 1.0054；D1c@1000权重丢失、v34恢复后删除和runs_5050范围事故摘要保留于[项目方法结果](research/results.md)，详细磁盘处置见本机[清理manifest](../maintenance/cleanup_manifest.csv)。额外Workspace旧closeout archive及其3090临时副本已按用户completed-project规则清除。指标仍属复用评测开发集，不是独立泛化结论。

## 重建与复核

从仓库根目录运行：

```powershell
python docs/method/evidence/scripts/build_ledger.py
```

该构建器只写三张文档CSV，不更改训练、数据或模型资产。运行后检查各表的header、唯一ID、外键与行数；旧汇总文件中的计数不能替代本地复核。更详细的证据等级与冲突处理见[ledger audit](evidence/ledger_audit.md)。
