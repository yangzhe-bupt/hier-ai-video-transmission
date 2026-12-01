# 当前实现与宽版实验

当前实现提供 `mstvsclike_common32` 和 `mstvsclike_common32_wide_detail`、固定载荷的 UDP 回环、缺失掩码恢复和特征优化。窄版与宽版的权重、配置和记录见[模型档位](../模型交接/Common32/)。[现有双机流程的正式检查点](../模型交接/residual_branches_moe_3bit/)使用另一套代码和特征协议。

| 入口 | 功能 |
|---|---|
| [Stage I](tools/stage1_codec.py) | 编解码器训练、无丢包评估、模型自检 |
| [3-bit 宽版 UDP](experiments/udp_3bit_wide_loopback.py) | 96 KiB/GOP，86 包，逐项验证无丢包重建 |
| [固定突发丢包](experiments/udp_common32_burst_comparison.py) | 窄版和宽版等载荷对照，可载入与 3-bit 宽版配套的恢复器 |
| [恢复器训练](experiments/train_wide_3bit_recovery.py) | 冻结编解码器，训练 64 通道掩码恢复 |
| [发送特征优化](experiments/evaluate_common32_refinement.py) | 同载荷、固定解码器的逐 GOP 离线搜索 |
| [特征蒸馏](experiments/train_wide_feature_distillation.py) | 编码器微调对照 |

从仓库根目录运行。将 `--reds-root` 指到本机保存 REDS 的目录。

```powershell
python -B '.\论文复现\当前实现\tools\stage1_codec.py' check --variant mstvsclike_common32_wide_detail --quantization-bits 3 --device cpu
python -B '.\论文复现\当前实现\tools\stage1_codec.py' evaluate --reds-root 'D:\Datasets\REDS' --full-frame-reds --checkpoint '.\论文复现\模型交接\Common32\wide_3bit_96kib\best.pt' --device cuda
```

当前实现的脚本会按照参数读取本地视频与数据集。运行历史实验时，显式传入下载的权重路径和本机数据路径。旧实验默认值保留了生成这些记录时的文件布局。提供的是核对过的现有评估实现。各次宽版训练记录未保存独立的完整源码快照，也没有记录训练时的 Git 提交号。
