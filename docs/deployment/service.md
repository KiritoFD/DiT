# 服务进程和请求接口

## 4090

- 工作目录 `/root/Workspace/DiT`。该运行目录没有Git元数据，runtime commit为UNKNOWN。
- Python `/opt/conda/envs/cu121/bin/python`，命令：

```bash
cd /root/Workspace/DiT
PYTHONPATH=. /opt/conda/envs/cu121/bin/python -u tools/gradio_ui/app_s4.py \
  --ckpt assets/flux-full/runs/S4_top8_flux_full_100k/checkpoints/0100000.pt,assets/flux-full/runs/S4_top8_flux_full_posttrain_1206_hz_qwen_area_matched_mix50/checkpoints/0115000.pt,assets/flux-full/runs/S4_top8_flux_full_posttrain_1205_std_envelope_pair/checkpoints/0110000.pt \
  --device cuda --no-gate --port 7860
```

2026-12-10只读复核快照：PID 2395249监听 `0.0.0.0:7860`，日志 `/tmp/dit_s4_gradio.log`。PID仅代表该次采样；以完整命令、cwd和端口重新核对为准。检查命令：

```bash
curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:7860/
```

2026-12-10清理批次后的采样中，本地和当时有效公网均完成真实生成、HTTP 200；该次检查时4090 S4和tunnel PID保持不变。服务接口提供Gradio UI、`/_start_ar`和`/_poll_ar`句幅请求。该次线上schema默认writer=苏轼（id=4）、raw script=行（3），自动转繁体开启；书家选择会限制支持书体。**这与项目原始需求“初始选择王羲之/行书”不符，已在本地源代码修正为王羲之(id=1)，切换书家时书体选项会联动过滤；受生产保护约束，本轮未将改动部署到4090或3090，线上默认值仍待维护窗口更新。**项目源代码默认参数为seed=0、50步、CFG=1、Heun、SDE gamma=0；部署副本的参数需在维护窗口回读确认。繁体转换为OpenCC s2t（缺OpenCC时使用zhconv zh-hant）。pair110为checkpoint默认模型。生产源码按checkpoint绑定stock `sd-vae-ft-ema`，scale=.17382337054525954，shift=1.227033472576295。

日志和入口检查：

```bash
ps -p 2395249 -o pid,ppid,lstart,etime,args
ss -ltnp | grep ':7860'
tail -n 40 /tmp/dit_s4_gradio.log
```

## 公网与隧道

2026-12-10历史采样时Quick Tunnel已注册，并转发`127.0.0.1:7860`。该日清理复采时，本地及公网真实生成“飞鹭天地”均成功，HTTP 200、PNG尺寸1102×304 RGBA且SHA相同；Gradio及有效tunnel进程当时均存活。另发现额外cloudflared进程，该次检查未触碰，并与有效生产入口区分核对。以上均为历史采样，不代表当前进程或域名仍有效；Quick Tunnel域名可能随进程重启变化。

## 3090

Qwen FreeToken PID 460651已在2026-12-09停止。停止前 `ft ctl stats` 显示 `active=0`；停止后8000端口关闭、worker退出、GPU从23,935 MiB降至15 MiB。其启动恢复profile见 [recovery.md](recovery.md)。

3090独立部署目录为`/root/Workspace/DiT-serving-S4`。2026-12-10 06:18及低负载测试后的快照记录app PID 514885、隧道PID 512448，工作目录为该路径、监听`0.0.0.0:7860`。这些PID是历史采样值。专用`venv`继承CUDA Torch 2.7.1+cu126 / torchvision0.22.1，并安装Gradio6.31。启动脚本：

```bash
cd /root/Workspace/DiT-serving-S4
nohup ./tools/serving/run_s4_3090.sh > logs/gradio_s4.log 2>&1 < /dev/null &
```

脚本加载full100、Qwen-area115k、pair110三个EMA checkpoint，默认pair110。3090专用app在Registry.load中把checkpoint内4090 VAE路径映射到隔离目录下已验证等价的stock VAE，scale=.17382337054525954、shift=1.227033472576295保持checkpoint值。三个checkpoint无内嵌decoder override。

UI和异步生成API与4090生产schema一致。2026-12-10采样时writer默认苏轼(id=4)，raw script默认行(3)，自动转繁体开启。访问使用Gradio Basic Auth，用户名和随机密码存放在`/root/Workspace/DiT-serving-S4/secrets/gradio_auth.txt`，文件权限600。该次复核中未认证`/config`、`/gradio_api/info`、`/gradio_api/queue/data`返回401，但`/openapi.json`返回200并匿名公开API schema；Basic Auth限制运行时Gradio接口，不隐藏schema。认证cookie可读取`/config`和`/gradio_api/info`。密钥不进入Git或普通日志。服务端生成操作为异步任务；客户端断流会返回仍在运行的任务结果，不等于取消。

2026-12-10低负载复测pair110默认请求，苏轼/行、4-step Heun、CFG1、SDE0、自动繁体关闭，输出单字“天”、PNG 304×304 RGBA：串行N=3端到端0.219/0.220/0.140秒；并发2请求都成功，耗时0.291/0.206秒，服务锁使GPU生成串行。另有单波4路请求成功（seed7301–7304，0.888–1.027秒），细节见[benchmark](benchmark.md)；这些样本只验证小并发可用，不表示容量。GPU空闲占用约2411/24576MiB。第一次100-step断流探索没有保留session/event标识；随后受控复测保留session并继续poll，客户端stream断开后仍完成，见[benchmark](benchmark.md)。服务端取消语义和单请求超时仍为NOT VERIFIED。高并发压力、长稳及冷启动p95未测。

健康与认证检查：

```bash
curl -u "$(cat /root/Workspace/DiT-serving-S4/secrets/gradio_auth.txt)" -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:7860/
```

2026-12-10修复早退输出计数后的快照记录app代码SHA-256 `c9a6ed52329723d44d503529cb99c4689faf92144acf21d1c17294c95b6cdce0`。当时3090 Quick Tunnel由临时隧道进程建立，只转发3090 loopback的7860；临时域名与PID未在本指南保留。公网认证真实生成“飞鹭天地”4/4通过；详细延迟样本见[基准记录](benchmark.md)。未认证Gradio POST返回401。Quick Tunnel域名可能改变。

四个完成的CPU评测watcher已按用户后续指示停止。其status、200/200结果、日志和锁文件保留；上述PID为历史快照。
