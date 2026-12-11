# 硬件与运行环境

本表记录2026-12-09部署环境快照；容量数据不代表任何挂载的长期状态。4090磁盘清理前后变化以`docs/maintenance/cleanup.md`逐窗口记录为准。

| 资源 | 4090 | 3090 |
|---|---|---|
| GPU | RTX 4090，24,564 MiB | RTX 3090，24,576 MiB |
| 调查时GPU占用 | 2,619 MiB，GPU 0%；包含当前S4和其他用户进程 | Qwen停服前23,935 MiB；停服后15 MiB |
| S4 Python | Conda `cu121`环境，服务正常监听7860 | 独立`DiT-serving-S4/venv`继承CUDA Torch 2.7.1+cu126/torchvision0.22.1，Gradio6.31 |
| S4进程RSS | app_s4约3.98 GiB；模型张量分配1690 MiB | app_s4约4.06 GiB；模型张量分配1362 MiB |
| Workspace文件系统 | 总约3.78 TB，已用约3.32 TB，可用约264.7 GB，约93% | 总约7.3 TB，可用约4.4 TB |
| 活动CPU评测 | 本次未发现DiT CPU watcher，其他项目任务活动 | 四个旧watcher按用户指示停止，评测产物和锁文件保留 |

3090模型文件与服务环境已经部署。UNIFIED_RAW备份逐项SHA/size和source映射验收PASS；CPU watcher进程已按用户要求停止，评测status与文件产物保留。

3090三模型启动加载约10.22秒，模型张量分配1362 MiB，整卡服务运行约2.4–2.5 GiB / 24 GiB。cloudflared独立隧道只代理本机7860。两路并发及单波四路请求均完成，证明低并发可用；容量压力、并发p95/吞吐、冷启动p95和长稳指标仍为 **NOT VERIFIED**。
