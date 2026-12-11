# Fsoft 蒸馏

`Fhard` 在 CPU 上从真实灰度字图提取五通道目标 `[I,S,Ũ,Ṽ,D]`：墨量、骨架、无向双角方向场和归一化有符号距离。`FsoftUNet` 只接收灰度图并输出同形状的可微预测，`I/S` 用二元交叉熵，方向与距离用 `smooth_l1`，骨架区域再乘 `1+4S`，对应 Sprint 1 的高曲率区域优先约束。

先由 CSV 建缓存。CSV 必须有 `image_path` 列，路径相对于 `--image-root` 解析，错误图像会在构建阶段被记录到 `manifest.json` 的 `rejected`。

```powershell
python tools/fsoft_distill/build_cache.py `
  --csv exp-std/csv/train.csv `
  --image-root . `
  --out runs/fsoft_distill/cache `
  --size 128
python tools/fsoft_distill/smoke.py --size 128 --base 8
python tools/fsoft_distill/train.py --config tools/fsoft_distill/config.smoke.json
```

训练入口只接受 CUDA，使用 BF16 autocast、`channels_last` 输入和 fused AdamW。每个 epoch 以临时文件替换 `latest.pt`，`manifest.json` 保留源行和拒绝原因，便于断点续写与审计。`smoke.py` 是合成形状/梯度检查，不代表真实数据训练结果。

