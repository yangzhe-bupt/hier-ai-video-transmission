# Common32 权重与评估索引

- 码率与画质对照见 [rate_comparison.csv](rate_comparison.csv)。各档目录包含 `best.pt`、推理配置、原始训练配置、轮次和选权重指标。
- 3-bit 宽版可搭配 [64 通道恢复器](wide_3bit_receiver/)。[实际 UDP 复测](wide_3bit_receiver/udp_validation.csv)和[多种子困难段测试](hard_window_udp.csv)均使用 96 KiB/GOP。
- 困难段 4 档无丢包评估、离线特征优化和蒸馏对照分别见 [画质表](hard_window_quality.csv)、[特征优化](hard_window_refinement.json)和[蒸馏实验](feature_distillation/)。蒸馏脚本的 `initial`、`rgb_only`、`distilled` 是同一 6-bit 宽版的对照，训练权重一并保留。

以下命令在仓库根目录用合成原片做 4 个 GOP 的无丢包 UDP 本机验收，实际发送 3-bit 宽版特征并核对解包后的码值与像素。

```powershell
$root = '.\论文复现'
python -B "$root\当前实现\experiments\udp_3bit_wide_loopback.py" `
    --checkpoint "$root\模型交接\Common32\wide_3bit_96kib\best.pt" `
    --narrow-checkpoint "$root\模型交接\Common32\narrow_6bit_96kib\best.pt" `
    --video "$root\模型交接\residual_branches_moe_3bit\verification\original.mp4" --max-gops 4 --device cpu
```
