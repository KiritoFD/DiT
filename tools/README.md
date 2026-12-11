# Tools目录

`tools/`保存数据构建、训练辅助、评测、部署和一次性研究脚本。脚本路径和CLI可能随实验分支变化；在使用前检查脚本、对应配置、数据manifest及运行记录。不要把历史文档中的脚本名称当作当前可执行合同。

## 查找入口

- [当前研究方法与数据合同](../docs/method/README.md)
- [实验身份与结果来源](../docs/method/experiments.md)
- [在线推理服务](../docs/deployment/README.md)
- [VAE工具及latent管线说明](../docs/vae_latent_contract.md)、[VAE工具索引](vae/README.md)
- 脚本按主题分布在`data_*`、`eval*`、`posttrain_*`、`style_matrix/`、`gradio_ui/`等子目录；其中历史实验脚本可能依赖已清理的远端文件或旧环境。

每次实验应从明确的配置入口启动，保留实际输入、checkpoint和评测身份。需要复现旧结果时，以原始记录和对应代码版本为准，不使用名称相似的最新脚本代替。
