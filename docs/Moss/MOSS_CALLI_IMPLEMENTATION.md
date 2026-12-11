# MOSS-Calli实施手册（旧版路径索引）

此路径被`training.md`和根目录`moss_assets.py`引用。旧版794行文档混合了未实现的V1训练蓝图与资产下载说明，已合并到本索引；**它不是可执行训练手册**。本项目MOSS实测止于V2剪枝P0–P2，P3恢复训练与50k训练均未启动。当前事实和证据见[MOSS-Calli README](README.md)及[V2实测结果](MOSS_CALLI_PRUNING_V2_RESULT.md)。

## 2. 资产下载工具

根目录[`moss_assets.py`](../../moss_assets.py)提供`inspect`、`download`、`verify`，只下载清单中的MOSS Transformer分片、FLUX.2 VAE、配置、参考pipeline和LICENSE；不下载`text_encoder/`、`tokenizer/`、`assets/`。脚本描述的是工具能力，不证明模型已下载或已训练；当前部署服务也未使用这些MOSS资产。

脚本历史用法：

```bash
python moss_assets.py inspect --root pretrained_models/moss_image_base_minimal
python moss_assets.py download --root pretrained_models/moss_image_base_minimal
python moss_assets.py verify --root pretrained_models/moss_image_base_minimal --sha256
```

下载需要网络；不要将旧实施方案中的PyTorch、环境、目录或50k训练命令当成当前服务运行依赖。
