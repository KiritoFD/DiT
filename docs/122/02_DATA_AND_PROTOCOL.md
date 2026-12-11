# 数据谱系与评测合同索引

规范数据版本、来源许可、支持度、字面标签及full-clean质量边界见[method/data.md](../method/data.md)；指标和固定面板限制见[评测协议](../method/research/evaluation.md)。本页保留容易混淆的阶段身份及复核入口。

## 不同数据身份

| 数据路线 | 应分别保留的事实 | 主要复核入口 |
|---|---|---|
| Top10 mid-clean / canonical矩阵 | 早期训练表26,002行；S/J矩阵resolved CSV为23,485行，不能互换。 | [S4合同与VAE映射](../method/evidence/data_models_followup.md)、[S矩阵指标](../1028/metrics/S_full.md) |
| Top8 binary | `train_binary.csv` 16,228行、实际15个writer×script槽；宋徽宗楷/草为760/1,139行。 | [binary数据合同](../method/data.md)、[实验结果与边界](../method/research/results.md) |
| Raw selection / new8 manifest | 选择汇总16,437、另一个new8 manifest16,428；binary训练表16,228。selection与binary差209，其中200个ID用于固定test、余9项去向UNKNOWN。 | [method/data.md](../method/data.md)、[Data.md](../../Data.md) |
| V5 / pure-clean / full-clean | `new/flux`是来源cohort标签，不等于最终图像是否由Klein重绘；pure/full-clean组成不同，不是只变图数的对照。 | [V5 snapshot](../1128/snapshot.json)、[数据规范页](../method/data.md)、[09质量审计](09_DATA_QUALITY_AND_CLEANING_20261204.md) |

ID未见、精确writer×script×character格未见、全局Unicode未见和作品来源留出是不同划分。固定eval200曾参与筛选，bootstrap不能估计训练seed或来源方差。full-clean“0 blank/56 high-ink”是规则旗标，不是人工坏图统计；坏图总数未知，详见09。

## 训练与复现入口

- Top8图像/latent、posterior-mode及shift/scale、STD与条件接口：[数据与VAE身份](../method/data.md)、[数据/模型追加核数](../method/evidence/data_models_followup.md)、[binary评测](../method/research/results.md)。Top10 latent合同另见[VAE合同](../vae_latent_contract.md)；坐标系不能混用。
- Support-sampling的合同和结果：[pilot报告](../1201/SUPPORT_SAMPLING_PILOT.md)、[机器可读JSON](../1201/support_sampling_pilot_results_20261202.json)。full-clean 100k→103k中singleton抽样share约9.0%→18.3%；这不是新增独立字形或质量收益证据。
- 固定noise/指标实现：[dataset.py](../../src/eval/dataset.py)、[metrics.py](../../src/eval/metrics.py)、[metrics_ink.py](../../src/eval/metrics_ink.py)。复核具体run须绑定样本CSV、顺序、设备及指标代码。
- 来源许可、原始manifest、图像及latent身份链见[数据证据索引](../method/evidence/data_evaluation_audit.md)与[Data.md](../../Data.md)。本地可读不证明上游授权或衍生物再分发权。
