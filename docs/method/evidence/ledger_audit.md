# 实验台账构建/身份审计记录

## 产物层级和复现

构建器为[`build_ledger.py`](scripts/build_ledger.py)，调用[`ledger/`](scripts/ledger/)中的历史/source和实验臂模块。运行命令：

```powershell
python -m py_compile docs/method/evidence/scripts/build_ledger.py
python docs/method/evidence/scripts/build_ledger.py
```

当前工作树原始CSV快照：`experiment_ledger.csv` 897行，`source_links.csv` 2,610行，`evaluation_observations.csv` 638行。主表status实测为`PARTIAL=555`, `UNKNOWN=283`, `FAILED=24`, `SMOKE_PROFILE=21`, `COMPLETED=9`, `ABORTED=3`, `PLANNED=1`, `NOT_STARTED=1`。主表与原始来源/观察由不同构建版本生成，不能把旧构建审计里的`source_links=2514`或早期终端摘要视为当前结果。

| CSV | 行数 | 分别代表 |
|---|---:|---|
| [`experiment_ledger.csv`](../experiment_ledger.csv) | 897 | run/arm/候选身份；status按当前行的标记/报告证据解释。 |
| [`source_links.csv`](../source_links.csv) | 2,610 | 原499注册、344 config、616 points、278异构eval、38 registry、36 summary及直接config/log/completion/spec/eval links。历史评测点与legacy注册可能是同一实例，不加成run数。 |
| [`evaluation_observations.csv`](../evaluation_observations.csv) | 638 | 616历史metric points + 22结构化matrix64/posttrain eval observation rows。 |

旧构建里`EVAL_SNAPSHOT`身份数和主表status曾分别列出；当前CSV已将符合条件的记录归并至现有record_type/status编码。历史registry摘要不够证明completion；completion reached step不等于final model acceptance。`source_links`更改过数据源与规则，其行数增加未逐行归因。调用构建器时会检查每条source link本地路径可存在；异地绝对路径由证据快照注明。
## 旧499注册与points ledger的关联

499行原始run_id全部由legacy registration source link留存；运行identity采用规范run_dir作为主键，因此16组`/assets_results/`救援副本与canonical path可通过前缀归一相联。归一是同一源路径而非同名短实验；SHA pair尚未全部检验时关联保持candidate，不用它抹掉原始registration行。

616评测点构成60条不同run_key×instance轨迹，其中39个时间戳在旧run目录出现，21个未登记于499表并以`eval-instance:` UNKNOWN身份独立保存。评测观察逐point保留protocol/step/N/metrics；eval step绝不充当run终点。此构建中616 metric point全部map到60个eval_instance key（39个对回legacy run，21个是unmatched placeholder），mapped不代表训练身份已证实。

344份resolved configs均在source_links中逐文件带SHA索引；96份精确关联到499条目，其余248个是unresolved plan/copy/其它run身份，不建立新运行。registry 38条和run summary36条保留source rows；status/指标不直接升级完成状态。异构`all_experiments_eval.json`278条分别link到source row；没有验证全局checkpoint/run identity，故278条都保留为未关联异构比较，不生成run；不会按相同exp名字强匹配。

## 正在验过的规范run例子

- **P125/ABC stage**：7条真实completion rows。P0 stop 51,323/requested100,000 SHA `e0aea…92e4`→ABORTED；P1 5k SHA `2935cf…66c9`、P2 15k SHA `10a424…b4bc`、P3A/B各20k completion；P3B runtime `eg_skipped=true`，不作EG因果run；P3B_probe 15,006列SMOKE_PROFILE；A 43,429/requested45k stopped=true SHA `41e1f5…19e97`→ABORTED。P1 initialization实际50k bridge，不是P0最后物理stop 51,323。
- **matrix64 S0–S7/J0–J3**：12个S/J arm各有E2 `raw/result.json`与paired `batch.csv`；本地没有训练terminal completion/checkpoint identity，所以只作evaluation-backed model arm，不声称完成身份闭环。S0/S1/S4按正式cold_start/matrix64映射；S编号历史方案变更已在unet/evidence文档记录。
- **Top8 V4/V5**：V4 config计划50k，snapshot中实际stop40,672，terminal checkpoint SHA本地缺→ABORTED；eval200fixed CPU N200在snapshot同点。V5由V4@40672 resume，训练完成60672 stopped=false、atomic SHA `0a81ac…ce1377`，CPU eval N200 `.521106/.430369/.271784/.017088/Frag1.172`；其数据/采样/LR与V4合并变化。
- **Decoder/mass/DPO**：identity记decoder planned10k、train metrics log到9,150、save到9k，没有10k completion；9k decoder确用在别的run cross-VAE eval。Decoder arm PARTIAL。Mass目录本地为空，PLANNED；Flow-DPO无preference manifest或queue，NOT_STARTED。
- **PatchGAN clean57k**：训练报告记录115k stopped=false和checkpoint SHA `6a90bb…9d76a40`，评测摘要已完成；当前本地缺eval CSV/complete文件，只把质量结果标E4 report evidence，不能称本地逐行可复算。
- **Qwen topology / area-match mix50**：两者训练身份、target dataset和parent identity相同但监督目标hash/目录不同。topology终点SHA `1d4daf…23710d`，area-match终点SHA `20a353…b2237` stopped=false；两组112.5k/115k/vae9k eval有complete与CSV SHA。area-match Kai9 InkIoU/InkMass/Frag改善相对topology arm，但相对pair110仍SSIM/LPIPS/InkIoU/骨架偏低；无第二seed/盲偏好。
- **面积匹配run状态来源**：21:08 snapshot是RUNNING@111,990；21:57 capture包含completion step115k stopped=false、SHA与3档eval-complete/CSV hash，因此状态按capture升级COMPLETED。不能把21:08旧live state称当前，亦不靠SSH超时判断terminal。

## 证据级别和未知规则

E1=checkpoint SHA/size、resolved config、runtime log、completion/identity；E2=原始逐样本评测CSV/JSON/frozen manifest；E3=实现源码（解释机制不能替换run身份）；E4=实验报告、Poster、人工审阅记录；E5=README/spec/dated snapshot/plan；E6=推测。表内source grade按字段对应最高/实际来源列出，不给整份文档泛化权威。

unknown具体写在run row的`status_basis`/`limitations`或crosswalk的`unresolved_reason`：例如“old summary lacks completion SHA”与“另一台机器当前不可达”的含义不同。跨硬件设备元数据若已发现硬编码，读训练host和评测wrapper时各列事实，不能把eval `device`字段拿来判训练设备。脚本只写文档CSV，不写训练/数据/资产目录。
