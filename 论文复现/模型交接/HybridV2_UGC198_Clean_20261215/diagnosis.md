# 画质停滞的诊断方案

现有模型把原始 720p 缩到 512×288 后才进入发送端。每个时空块选取 104 个系数，32 个基础系数和两组 36 个增强系数。即使 P6 选择 32 个增强通道，信息来源仍然受限。原始满层大小为 (32 × 16 × 16 + 3 × 32 × 12 × 16) × 6 × 6 = 958464 bit/s。压缩后平均值较小不代表可在每个 GOP 固定追加同样多的比特，需核对压缩字节及峰值。

运行 sweep_clean_dev.py 后读 diagnosis.json。每项在相同 64 个验证 GOP、全通道、无丢包下比较。结果为相邻处理方式的差值，不能解释为独立因果贡献。

| 比较路径 | 隔离的问题 | 下一步实验 |
|---|---|---|
| resize 与原图 | 缩小和上采样的损失 | 若损失大，试从全分辨率提取残差特征，映射到现有增强通道 |
| fixed_float 与 resize | 固定频率截断和压扩裁剪 | 对照空间、时间频率分配与可学习投影 |
| sender_float 与 fixed_float | 发送端预滤波 | 对照冻结发送端与低学习率联合训练 |
| quantized 与 sender_float | 6 位码字离散化 | 先调分组量化尺度，核对实际压缩字节和 P6 峰值 |
| core 与 quantized | 接收端基础修复 | 比较修复前后误差及运动区域 |
| full 与 core | 720p 细化头 | 对比关闭、减小残差强度、邻帧对齐三组 |

浮点路径仍保留压扩和范围裁剪。权重扫描在相同旧版标定曲线下启用真实 P6 分包与模拟丢包。插值系数 0 对应原版，1 对应 EMA。若无合格候选则回退原版。验证集只负责选型。选型后另行固定标定方法、随机种子与带宽曲线，复测 24 个视频，并增加未参与历次比较的新片段。

## 图像增强实验

当前 720p 输出已经经过细化。接收端将四帧平均池化、单帧 5×5 像素重排结果和缺失掩码组合成 83 通道输入，预测上限为 ±0.12 的 RGB 修正。帧均值没有显式运动对齐，可能导致运动边缘重影，尚需实测。脚本固定同一份接收端特征，比较修复前后画面的混合比例 0、0.25、0.5、0.75、1，同时记录四帧相邻帧差与原始帧差的平均绝对偏差 temporal_l1。之后再测试 GOP 内相邻帧对齐和置信度门控。不得向接收端提供原图或未计入码率的发送端特征。记录每视频 PSNR、LPIPS、帧差误差、失败数与端到端延迟。离线增强如需额外未来帧，应单列等待时间。

## 研究依据

- [Zhang 等，LPIPS](https://openaccess.thecvf.com/content_cvpr_2018/papers/Zhang_The_Unreasonable_Effectiveness_CVPR_2018_paper.pdf) 与 [Blau、Michaeli，Perception-Distortion](https://openaccess.thecvf.com/content_cvpr_2018/papers/Blau_The_Perception-Distortion_Tradeoff_CVPR_2018_paper.pdf) 支持区分像素误差和感知评价。不能据此断言 LPIPS 与 PSNR 必然反向。
- [Wang 等，DNI](https://openaccess.thecvf.com/content_CVPR_2019/papers/Wang_Deep_Network_Interpolation_for_Continuous_Imagery_Effect_Transition_CVPR_2019_paper.pdf) 提供同源模型权重插值的思路。
- [Yang 等，MFQE](https://openaccess.thecvf.com/content_cvpr_2018/papers/Yang_Multi-Frame_Quality_Enhancement_CVPR_2018_paper.pdf) 与 [Chan 等，BasicVSR++](https://openaccess.thecvf.com/content/CVPR2022/papers/Chan_BasicVSR_Improving_Video_Super-Resolution_With_Enhanced_Propagation_and_Alignment_CVPR_2022_paper.pdf) 启发对齐后融合相邻帧。这里只建议测试轻量版本。
- [Ballé 等，端到端压缩](https://arxiv.org/abs/1611.01704)、[Kamisli 等，变码率量化](https://arxiv.org/abs/2402.18930) 以及 [Jia 等，DCVC-RT](https://openaccess.thecvf.com/content/CVPR2025/papers/Jia_Towards_Practical_Real-Time_Neural_Video_Compression_CVPR_2025_paper.pdf) 提供率失真优化、量化与单尺度特征提取方向。
- [Cheng 等，GRACE](https://arxiv.org/abs/2305.12333) 采用多丢包条件收发联合训练。当前 loss 阶段固定发送端，需对照后才能判断是否值得更换策略。
