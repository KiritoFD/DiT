# 历史里程碑Poster脚本

`tools/milestone_poster.py`按manifest拼接已有图片，不生成图像或重算指标。脚本与此处JSON是历史展示工具，不构成当前评测合同。

复用前检查[`tools/milestone_poster.example.json`](../tools/milestone_poster.example.json)字段、每张图的样本身份、Writer/Script、GT来源和评测协议。不同数据/模型协议应分开成图；禁止按文件名字典序配对、静默跳过缺图或套用错误的Writer映射。

使用`tools/milestone_poster.py`前先查看其当前参数说明；图片应在执行机器本地，避免为展示整模型或整批数据传输。输出poster应保留selection manifest，以便追溯确切输入路径和样本ID。旧的里程碑评测helper含宽松权重加载逻辑，不应用于科学复测。

当前评测定义见[评测方法](method/research/evaluation.md)，实验身份见[规范账本](method/experiments.md)，展示素材来源见[图录](archive/README.md)。
