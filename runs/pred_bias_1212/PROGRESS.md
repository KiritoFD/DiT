# 原扫描生成实验

3090 的 /root/Workspace/DiT，工作目录 runs/pred_bias_1212。raw_binary 是首版，raw_binary_v2 才是生成训练集。母表与首版图均保留。s4_corrected.log 是生效日志，训练计划 seed 90，50K。只读检查 tmux pb_s4_corrected 和 raw_binary_v2/S4/train.jsonl。旧服务与本次训练分开。

图像 ID 和顺序固定，改标清单 250 行。恢复必须使用相同的修订标签和最新完整检查点。回退时在另一个干净目录使用未改表，保留当前结果。文档见 docs/pred_bias/binary/training.md。

3090 denoised_v1 已通过缓存和配置检查，104779 行，独立于当前 v2。保留 raw_binary_v3 的 STD 和 remap。

clean7 已在 3090 assets/clean7 完成 CPU 构建，102508 张，配置与 STD 检查通过。

原图 v2 已停于 29140。当前 tmux clean7_s4，runs/clean7/S4，seed 90，50K，从头训练。

4090 clean7_pair 启动成功，逐步校准，00:50 到 2310，运行根 runs/clean7_pair/S4。
