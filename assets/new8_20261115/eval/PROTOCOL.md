# new8 评测协议（2026-11-15 修订）

| 面板 | 文件 | n | 口径 | 解释 |
|---|---|---|---|---|
| seen | eval_seen.csv | 225 | 训练图本身（img_id ⊂ train.csv） | 复现/记忆参考，非测试 |
| test200 | eval_test200.csv | 200 | train.csv 分层留出（按书家×书体比例，seed=20261115，排除 eval_seen） | **唯一干净测试集** |
| unseen | eval_unseen.csv | 438 | 8 个训练外 (书家,书体) 组合 | 组合泛化分析，非主测试 |

train.csv 现 16,228 行 = 原 16,428 − test200 200 张（原版备份 train_r1_16428.csv）。
训练于 2026-11-15 12:22 UTC 重启（runs/S4_scratch_r2 存档至 step ~10,550）。
