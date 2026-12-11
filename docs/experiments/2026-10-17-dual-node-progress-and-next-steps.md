# 2026-10-17 双机吞吐与容量历史索引

> 本页是2026-10-17历史快照，不是当前运行状态、部署合同或全局模型Pareto。设备、队列、ETA及下一步建议仅适用于当时窗口；当前事实以部署文档、实验台账和带时间戳的原始证据为准。

## 当时保留的工程测量

| 项目 | 历史测量 | 合同与边界 |
|---|---:|---|
| 4090环境 | torch 2.5.1+cu121，driver 590.48.01 | “torch 2.1.2”只是旧兼容分支的静态提示 |
| REPA异步预取 | 4.25→5.12 step/s，+20.5% | 20L×384、B192、`w_repa=.03`、各80步；缓存张量逐位一致，不代表训练轨迹逐位一致 |
| guided compile | 5.40→5.72 step/s，+5.9% | `max-autotune-no-cudagraphs`+`fullgraph`短测；启动编译约8分钟，未证明长训收益或可与预取相加 |
| batch校准 | B384 OOM；B320 22.43GiB；B288 19.90GiB | 4090的20L×256 probe；B288是当时profile选择 |
| 48节点DINO cache | 26,002张约31s（853 img/s）；扩增77,823行、14.2GiB，`miss=0`、`xcheck_fail=0` | 离线重建方案；不表示当前节点或缓存仍在运行 |

完整 profile 见 [infra runtime](../infra/runtime_20261017.md)、[profile JSON](../../assets/infra_profile_20261017/summary.json) 和 [容量方法页](../method/models/capacity_and_compute.md)。

## L20（20L×384）收敛与风格轴

原报告的 `v90A_20L_stdstrong` 记录到200k；以下为同一历史 `eval200fix` 合同的主要曲线。`frag`=生成连通块/GT连通块，理想值接近1，不能把更低值自动解释成更好。

| step | SSIM | ink-SSIM | LPIPS | MSE | frag |
|---:|---:|---:|---:|---:|---:|
| 100k | .5520 | .4002 | .3789 | .9544 | 1.9074 |
| 150k | .5625 | .4081 | .3687 | .9173 | 2.1240 |
| 170k | .5653 | .4072 | .3656 | .9059 | 2.2023 |
| 190k | **.5674** | **.4079** | .3639 | .9002 | 2.1620 |
| 200k | .5668 | .4066 | **.3638** | **.8990** | 2.1584 |

历史收敛证据：末段loss约.271–.273、grad-norm .06–.17、190k后SSIM仅千分位变化、末段LR 5e-6。该表支持“不要仅按最后checkpoint选模型”，不支持跨合同的普遍结论。

当时 `style_eval.py` 使用reference 4,000、gallery 2,907、real query 1,093、23 prototypes；`eval200fix`为187字（seen125、unseen62）。

| 集合 | S | mAP | Top-1 | HWD-CN | Style-MMD | XCTAcc |
|---|---:|---:|---:|---:|---:|---:|
| real_real | .9074 | .1447 | .1656 | 2.6147 | .0540 | .3256 |
| real_real_loo (reference upper bound) | .9177 | — | — | — | — | — |
| real_other_writer | .9047 | .0938 | .0733 | 3.0434 | .0757 | .2603 |
| ttf_only | .8053 | .1494 | .1283 | 6.7396 | .2438 | .2679 |
| V84A @150k | .9079 | .1805 | .2353 | 2.3864 | .0222 | .4107 |
| V84A @200k | .9062 | **.1841** | .2567 | 2.4934 | .0264 | .4643 |
| L20 @150k | **.9112** | .1728 | .2406 | 2.1031 | .0152 | .3929 |
| L20 @160k | .9103 | .1773 | **.2941** | 2.0955 | **.0131** | .3929 |
| L20 @200k | .9096 | .1775 | .2727 | **2.0847** | .0143 | .3214 |

Unseen-character（62字）：V84A@200k S=.9087/Top-1=.2097/HWD-CN=3.8539；L20@160k .9108/.2903/3.7792；L20@200k .9122/.2097/3.8074。L20风格Top-1在160k达峰（29.41%，unseen 29.03%）并在200k下降；mAP略低于V84A。SSIM-best与style-best不是同一checkpoint。

## 四个run配置与同step对照

| run | architecture | params | batch | REPA | node | step/s | memory |
|---|---|---:|---:|---|---|---:|---:|
| V84A `v84A_std_cond` | 12L×512/8h | 58.49M | 288 | no | 4090 | 4.85 | ~21GiB |
| L20 `v90A_20L_stdstrong` | 20L×384/8h | 53.88M | 192 | no | 4090 | 5.35 | 21.5GiB |
| V84D `v84D_std_deep24L` | 24L×512/8h | 115.96M | 288 | .03 | 48 | 2.05 | 46/48GiB |
| L20-w256 `v90B_20L_w256_b288` | 20L×256/4h | 24.36M | 288 | no | 4090 | **6.25** | 19.9/24GiB |

Reported sample throughput was about 590/s (V84D), 1,027/s (L20-h384), 1,397/s (V84A), and 1,800/s (L20-w256). These are device/run-specific historical observations, not a controlled cross-hardware ranking.

历史 `eval200fix` SSIM矩阵（187图、CFG1、Heun50）：

| step | V84A | L20 | V84D+REPA | L20-w256 |
|---:|---:|---:|---:|---:|
| 5k | .5216 | .5143 | .5242 | — |
| 10k | .5281 | .5177 | **.5334** | .5175 |
| 15k | .5280 | — | .5366 | — |
| 20k | .5332 | .5177 | .5431 | — |
| 25k | .5342 | — | **.5456** | — |
| 40k | .5424 | .5227 | running | — |
| 50k | .5454 | .5237 | running | — |
| 55k | **.5469** | — | — | — |
| 200k | **.5846** | .5668 | — | — |

V84D@25k .5456与V84A@55k .5469接近；但V84D同时改变深度（12→24层）和REPA，约2.2×样本效率只能归于联合方案，不能单独归因任何一项。L20-w256@10k .5175与L20-h384@10k .5177接近，但这只是早期信号，不能推断长训宽度等价。`frag`、SSIM来自不同流时不能跨表排名。

The style table has only 187 evaluation characters and 62 unseen characters. Small Top-1 differences are noisy; the original report recommended more samples or repeated seeds before treating 2–3 percentage-point changes as findings.

## 历史建议与证据边界

原报告建议过12L×512+REPA单变量试验、24L×256候选和更大深宽矩阵。它们是当时建议，不证明试验启动或完成。已移除当时的队列、预计完成时间、PID、swap/磁盘状态与“当晚运行”安排，避免被误当作当前计划。

本页被[迁移与训练工程审计](../method/evidence/transfer_engineering_audit.md)引用，保留以供历史追溯。远端源码、profile日志和style输出可能不在当前checkout；run身份与完成状态须回查resolved config、completion及逐样本评测证据。这里的数字不是当前部署默认值。
