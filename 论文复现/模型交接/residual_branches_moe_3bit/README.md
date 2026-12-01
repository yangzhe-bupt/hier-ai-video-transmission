# 双机兼容性验证包

使用 `residual_branches_moe_3bit`。由 `source/tools/40_residual_full_codec.py` 的 `factory()` 构造，再以 `strict=True` 加载 `best.pt` 中的 `model`。检查点原样保留编码器、解码器、公共与个体分支、MoE、优化器状态和训练记录。`source/step`、`source/tools`、`source/packet` 来自该次训练的快照。`source/practice/models` 是从同一项目归档补齐的运行依赖。训练时的 Git 提交号缺少记录，提交版本与训练来源见[交接清单](../双机测试_交接清单.md)。

验证时连续四帧逐帧中心裁剪到 256×256，转 RGB，再除以 255。调用 `eval()` 后，公共和个体分支都将特征裁剪到 `[-1,1]`，使用步长为 `2/7` 的均匀舍入，得到 0–7 码值。特征量化前直接使用分支输出。分支形状和完整设定见[模型配置](config.json)。

## 在两台机器上做同一份本地验收

从仓库根目录运行。参考环境为 Python 3.11.17、PyTorch 2.6.0+cu124、OpenCV 5.0.0，另需 NumPy 和 Matplotlib。

```powershell
python -B '.\论文复现\模型交接\residual_branches_moe_3bit\verify_checkpoint.py' --device cpu
```

该命令重建随包提供的 16 帧合成测试原片，输出到同目录下的 `verification_local/`。参考结果是 **21.279785 dB**，按 MP4 写出前的中心裁剪 RGB 像素计算。合成片用于核对输入、权重加载和像素输出。正式模型还在官方 REDS 验证 750 个 GOP 上独立复评为 **21.215945 dB**。[验证原片](verification/original.mp4) · [参考重建](verification/reconstruction.mp4) · [样例指标](verification/metrics.json) · [独立评估](training/independent_validation.json)
