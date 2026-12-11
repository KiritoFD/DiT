# UNIFIED_RAW 双机备份验收

## 数据身份与覆盖范围

本次验收日期为2026-12-09。4090源目录是`/root/Workspace/xy/UNIFIED_RAW`；该目录是2026-10-05由MCCD原始ZIP与HCSU三类图像经统一图像质量筛选、极性校正和256×256灰度归一后的清洗版本。该备份证明这套清洗数据在3090上的副本、索引映射与传输内容完整；它**不包含所有上游未裁剪原图，也不证明覆盖其它日期或处理合同的历史数据包**。

| 范围 | 行/图数 | 字节或口径 | 说明 |
|---|---:|---:|---|
| 原始四源manifest | 412,169行 | 55,647,929B | MCCD 372,862、HCSU-Wild 32,287、Bei 3,240、Tie 3,780；清洗前追源表 |
| clean manifest | 393,486行 | 36,302,563B | MCCD 355,065、Wild 31,435、Bei 3,236、Tie 3,750；源端全部`image_path`可读取 |
| 清洗拒收 | 18,683行 | 无输出PNG | 笔宽>60px 12,984、非CJK/异常标签5,409、空白290；与412,169−393,486闭合 |
| 去重前clean PNG | 393,486张 | 6,499,035,244B | 逐文件`stat().st_size`合计 |
| 逐字节唯一PNG | 341,606张 | 5,762,419,527B | SHA-256精确去重，按clean CSV首次出现行选代表图 |
| 精确重复 | 多余51,880张 | 736,615,717B | 48,149个重复hash组，每组保留一张代表图 |

3090目标路径为`/root/Workspace/calligraphy_backup/UNIFIED_RAW`。PNG按`imgs/<SHA前两位>/<完整SHA256>.png`存储。`index/unique_manifest.json`逐个唯一hash列出代表`img_id`、源相对路径、大小、内容hash路径及该重复组的全部`source_ids`；`index/source_aliases.csv`逐条clean行记录source img_id、原image_path、内容SHA、目标路径和代表标记。该索引把去重文件集无损映射回原训练CSV。

## 传输与完整性结果

图像由4090经SSH端口10321直接推送到3090，没有经过本地电脑或第三方中转。4MiB随机探针实测约17MiB/s；源、目标SHA一致后移除探针。5.762GB唯一PNG传输拆成SHA前缀0–f共16个tar包，逐包记录字节数和SHA-256；目标端逐包SHA一致后解包，临时tar已在两端移除。

3090目标端以低优先级进程逐项重算PNG SHA，并核对SHA文件名和unique manifest：

| 检查项 | 实测结果 |
|---|---:|
| 目标PNG数 / 预期数 | 341,606 / 341,606 |
| `stat().st_size`总和 / 预期 | 5,762,419,527B / 5,762,419,527B |
| PNG缺失 / 多余 | 0 / 0 |
| 大小不符 / SHA-256不符 | 0 / 0 |
| clean CSV / `source_aliases.csv`行数 | 393,486 / 393,486 |
| CSV `img_id`集合与alias集合 | 相同 |
| unique manifest内`source_ids`总数 / 去重数 | 393,486 / 393,486 |
| `source_ids`与clean CSV集合 | 相同 |
| alias目标缺失 / alias SHA关系错误 | 0 / 0 |
| 元数据、原始清单、报告、构建脚本SHA | 11项全部通过 |

备份内包含412,169行的`index/raw_manifest.csv`、clean CSV、四个id map、两个源报告及清洗脚本。关键索引SHA-256：

- `index/unique_manifest.json`：`af7fdd98d9bc900c5990e02a4bd88e533b989c555d47fb542d00cd257ddf063d`
- `index/source_aliases.csv`：`3d6cf7beb849cb45c2af706c68d3dafed8b5df6112f6398ce1729e8a016a5f8e`
- clean CSV：`24ace18ca6524c2f17821839499b50b195d6cf957da8d7582c42027ea8e96c6f`
- raw manifest：`2dc77894135115bbdaaf8761b1692816ed852a1b86877005923257e924726c98`

验收明细、备份文件清单及bundle SHA列表分别位于备份内`provenance/verification_20261209.json`、`provenance/backup_manifest.json`和`provenance/bundle_hashes.sha256`。4090 staging在验收时有341,606张代表图；3090图像目录有同数PNG且无非PNG文件。**本次UNIFIED_RAW副本验收PASS。**

5,762,419,527B是每张唯一PNG的`stat().st_size`总和，即逻辑文件内容字节。`du -sb`还计入目录项和文件系统记账成本：当时4090 staging图像目录约5,801,118,535B，3090最终根目录约6,033,452,350B。两个目录`du`值不应替代逐文件大小求和或作为内容等价判据。

## 传输安全与源端边界

传输使用4090→3090专用长期SSH身份；本页只记录公钥fingerprint，不包含私钥：

- 4090→3090：`SHA256:B8NjwhDTCpA0zY57QttSlaS1janUsVEGaOpgMm6gzeo`
- 3090→4090：`SHA256:cxuXfUYlrVABTkmte2n3fpssLNWiRRSlxpGdL8J8mwc`

传输未改名、移动、删除或覆盖4090源数据；两端S4与Cloudflare服务均未因本次数据备份操作重启。此PASS仅覆盖本页界定的clean/unique UNIFIED_RAW合同，不外推为全部上游原图、未清洗源或其它历史数据包都已备份。
