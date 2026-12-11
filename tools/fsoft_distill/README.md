# Fsoft 蒸馏

`Fhard` 唯一来源是 `tools.geometry_memmap.fields.build_fields`。Fsoft 读取 `metadata.json`、`geom_128x5.mmap`、`valid_bitmap.npy`、`completed_bitmap.npy` 和 `manifest.parquet`，按每个 manifest 的 `image_path` 从 `source_root` 加载真实灰度输入。缓存 int8 目标按 metadata 中的 `scale` 和 `zero_point` 反量化，输入灰度采用白底1、黑墨0的 `fields.load_gray` 口径。`I/S` 用二元交叉熵，方向与距离用 `smooth_l1`，骨架区域再乘 `1+4S`。

先启动 ETL 写缓存，然后启动 Fsoft。训练启动后会等待 20,000 个可用 train 行；ETL 继续运行时，Fsoft 按 ready rows 逐批训练并周期刷新 bitmap，不等全量缓存。缓存全部完成后，流式预热阶段结束，Fsoft 从当前权重开始对全量有效 train 行执行配置指定的 5 个完整 epoch。checkpoint 每 500 步写入临时文件后原子替换，记录 optimizer、stream/full 阶段、轮次行序、batch cursor 和 Python/NumPy/PyTorch/CUDA 随机状态，可从当前训练位置恢复。

```powershell
python -m tools.geometry_memmap.build_memmap --csv <manifest.csv> --root <image-root> --out runs/kg_s4_agile/cache
python tools/fsoft_distill/train.py --config tools/fsoft_distill/config.smoke.json
```

训练入口只接受 CUDA，使用 BF16 autocast、`channels_last` 输入和 fused AdamW。默认输出 `runs/kg_s4_agile/fsoft/status.json`、`heartbeat.json`、`train.log` 和 `latest.pt`。stdout 与日志默认每50步记录步数、loss、ready rows 和 samples/s，每500步原子保存 checkpoint。验证合成端到端链路可运行 `python -m tools.fsoft_distill.integration_smoke`；该命令不代表真实训练结果。

