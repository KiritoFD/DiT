# 恢复、停止和回滚

## 旧DiT-XL公开基础权重

旧XL训练配置需要的官方公开权重 `DiT-XL-2-256x256.pt` 不属于当前S4在线模型。若旧实验要复跑，可在仓库根目录恢复：

```bash
mkdir -p data/pretrained/pretrained_models
wget -O data/pretrained/pretrained_models/DiT-XL-2-256x256.pt \
  https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-256x256.pt
```

`src.utils.download.download_model()`使用此查找和下载目录；恢复的只是公开初始化权重，不会恢复旧训练终点或评测产物。

## 3090 Qwen FreeToken恢复

Qwen服务于2026-12-09按用户授权停止，以释放3090显存。实际profile记录如下。密钥值不写入文档，恢复时由脚本从已有密钥文件读入。

```bash
cd /root/Workspace/qwen4-freetoken-mtp/runtime
export PORT=8000 CTX_SIZE=188416 KV_TOKENS=188416 PREFILL_CHUNK=2048
export KV_CACHE_DTYPE=int8_per_token_head MTP_STEPS=3
export FREETOKEN_QWEN4_MTP_HIDDEN_RMS=full
bash serve-linux.sh freetoken-fused \
  /root/Workspace/qwen4-freetoken-mtp/runtime/runtimes/freetoken \
  /root/Workspace/qwen4-freetoken-mtp/runtime/models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  /root/Workspace/qwen4-freetoken-mtp/runtime/qwen4-api.key \
  /root/Workspace/qwen4-freetoken-mtp/runtime/models/qwen4/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  /root/Workspace/qwen4-freetoken-mtp/runtime/models/qwen4/mmproj-F16.gguf
```

启动后检查 `/health`、`/v1/models`、认证和GPU占用。原活跃服务未设置 `FREETOKEN_API_KEY`，恢复脚本会启用现存key文件认证，这是有意补齐访问控制后的恢复方式。

## 4090当前服务

2026-12-10采样时服务仍在运行。禁止以本节命令重启4090。模型与API问题优先通过只读日志和健康接口判断：

```bash
curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:7860/
tail -n 80 /tmp/dit_s4_gradio.log
nvidia-smi
```

此服务三个模型一起载入，pair110为checkpoint默认。生产schema当前默认书家为苏轼、行书和自动转繁体。三模型使用stock `sd-vae-ft-ema`，scale=.17382337054525954、shift=1.227033472576295。需要回滚默认选择时先检查UI的checkpoint默认设置和线上行为。不要改动运行中的4090服务、Quick Tunnel或文件。

## 3090 S4恢复

3090专用目录为`/root/Workspace/DiT-serving-S4`，服务使用`venv/bin/python`、CUDA Torch和Gradio6.31。以下PID是2026-12-10的历史采样值；执行前应重新查询服务PID。检查运行状态、认证健康与GPU：

```bash
ps -p 514885 -o pid,ppid,lstart,etime,args
curl -u "$(cat /root/Workspace/DiT-serving-S4/secrets/gradio_auth.txt)" -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:7860/
tail -n 80 logs/gradio_s4.log
nvidia-smi
```

启动和恢复命令：

```bash
cd /root/Workspace/DiT-serving-S4
nohup ./tools/serving/run_s4_3090.sh > logs/gradio_s4.log 2>&1 < /dev/null &
```

2026-12-10对脚本做了静态核对：`bash -n`通过，文件可执行；工作目录、解释器、三个checkpoint参数和当前服务进程命令相符。本次没有停止/重启3090服务，因此恢复流程尚未经过真实冷启动演练。当前进程使用`--auth-file secrets/gradio_auth.txt`；不要打印该文件内容。

修复拒绝输入回调后最近实测app_s4 PID为514885，SHA-256为`c9a6ed52329723d44d503529cb99c4689faf92144acf21d1c17294c95b6cdce0`。以下停止命令在3090实时解析唯一匹配进程；匹配数不是1，或完整命令未确认是专用目录下的7860 S4服务时会立即失败：

```bash
set -euo pipefail
mapfile -t pids < <(pgrep -f '[a]pp_s4.py.*--port 7860')
[[ ${#pids[@]} -eq 1 ]]
pid=${pids[0]}
cwd=$(readlink -f "/proc/$pid/cwd")
args=$(ps -p "$pid" -o args=)
[[ "$cwd" == "/root/Workspace/DiT-serving-S4" ]]
[[ "$args" == *"app_s4.py"*"--port 7860"* ]]
printf 'Stopping verified S4 PID %s\n' "$pid"
kill -TERM "$pid"
while kill -0 "$pid" 2>/dev/null; do sleep 1; done
```

Basic Auth凭据位于权限600的`secrets/gradio_auth.txt`，不写入Git和文档。三份模型SHA、stock VAE及STD provenance见`models.md`。健康检查凭据路径使用绝对路径，可从任意cwd执行。真实冷启动恢复演练尚未执行。

cloudflared二进制在`bin/cloudflared.direct`，从4090直接复制并校验SHA。2026-12-10历史采样记录Quick Tunnel已注册，启动日志在`logs/cloudflare_quick_tunnel_final.log`。Quick Tunnel域名和进程号均为临时值，操作前应从当前日志读取实际地址。申请曾有429限流，之后QUIC注册成功：

```bash
cd /root/Workspace/DiT-serving-S4
nohup ./bin/cloudflared.direct tunnel --url http://127.0.0.1:7860 --no-autoupdate --protocol quic > logs/cloudflare_quick_tunnel_final.log 2>&1 < /dev/null &
```

Quick Tunnel域名是临时的。通过日志获取实际地址，再以Gradio Basic Auth测试公网登录和句幅API。2026-12-09公网三模型切换通过，pair110默认的`/_start_ar`/`/_poll_ar`认证请求真实生成“飞鹭天地”4字；未认证生成POST返回401。4090现有服务和tunnel维持独立。
