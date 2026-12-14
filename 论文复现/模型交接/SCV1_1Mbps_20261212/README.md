# SCV1：约1Mbps分层模型交付

本目录交付毕然于2026-12-12完成的密集数据15轮模型。它在已训练的Common32骨干上增加可学习的16×16基础/残差瓶颈，并联合训练基础层、目标5组增强及额外增强前缀。

## 权重和接口

- 推理权重：[`weights/scv1_common16_6bit_epoch15.pt`](weights/scv1_common16_6bit_epoch15.pt)，第172560步，约2.73MB。
- [`weights/model_card.json`](weights/model_card.json)记录校验值、输入规范及来源完整断点的SHA256。
- 权重仅包含模型状态及必要元信息，不包含优化器、随机状态、个人路径或数据集；完整可续训断点保留在原训练机。
- 输入：`[B,4,3,256,256]`，BTCHW、RGB、float32、`[0,1]`；整帧等比例缩放后补零，不做中心裁剪。
- 基础层：`[B,1,32,16,16]`；增强层：`[B,3,32,16,16]`，按通道分8组。
- 6-bit量化。默认目标档为基础层+前5组增强，21个SCV1包/GOP，24fps、4帧/GOP。
- SCV1的组号、形状及包格式与旧MVSC两分支接收器不同，不能直接替换旧双机脚本的checkpoint。

## 同一独立测试集结果

25个保留视频、232个抽样GOP/928帧；256×256、24fps、无人工丢包、无音频。

| 档位 | 含控制预留的估计预算Mbps | 训练前PSNR | 本次PSNR | 训练前LPIPS | 本次LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 基础层 | 0.372384 | 19.6237 | 20.5674 | 0.538226 | 0.403971 |
| 基础+5组增强 | 0.975024 | 20.9188 | 21.5989 | 0.463609 | 0.318824 |
| 基础+8组增强 | 1.336608 | 20.9641 | 21.6532 | 0.456672 | 0.324898 |

目标档PSNR增加0.6801dB，LPIPS下降31.23%。码率配置保持不变。目标档纯载荷为0.847872Mbps，含IPv4/UDP数据头为0.917424Mbps；再预留1200字节/GOP的控制与反馈，得到0.975024Mbps估计。这里不声称已测得完整无线链路总开销。

训练使用180个来源、11504个GOP，完整遍历15轮，共172560次训练尝试。策略包含6-bit STE微调、GOP一致水平翻转、联合前缀重建、小权重LPIPS/边缘/帧间损失及余弦学习率。按固定验证集综合分数选权重，测试集不参与选型。详细指标见[`results/training_metrics.json`](results/training_metrics.json)。

## 安装与验证

在本目录执行，建议Python 3.10。已验证环境为PyTorch 2.9.1；CUDA训练环境使用cu126，CPU检查不需要CUDA。

```powershell
python -m pip install -r requirements.txt
python -B verify_model.py
```

`verify_model.py`在CPU加载交付权重，检查0/5/8组的无丢失分包往返。它使用合成输入，只验证接口，不评估画质。首次使用LPIPS评测时需准备AlexNet权重；该依赖没有打包在此目录。

代码加载：

```python
from scalable.runtime import configure
configure()
from scalable.model import load_model
model, info = load_model('weights/scv1_common16_6bit_epoch15.pt', 'cpu')
model.eval()
# video: [1, 4, 3, 256, 256], RGB [0,1]
# with torch.no_grad(): reconstructed, auxiliary = model(video, 5)
```

## 本机UDP视频演示

`demo_udp_video.py`使用独立发送/接收进程，视频经过真实127.0.0.1 UDP；TCP传控制消息及AAC音频。提供本地24fps有声视频，Windows示例：

```powershell
python -B demo_udp_video.py --video 'D:/videos/input_24fps.mp4' --checkpoint './weights/scv1_common16_6bit_epoch15.pt' --output 'D:/PING_outputs/scv1_demo_new' --seconds 180
```

输出目录必须是新目录；示例沿用训练机D盘路径保护。脚本输出有声重建MP4、左右对比、逐包CSV及JSON报告。协议实现见`scalable/packets.py`，模型见`scalable/model.py`。`vendor/source`提供实际依赖的原工程源码快照，避免仓库其他主干后续更新改变模型结构。

已经完成的3分钟单片演示：4320帧、22680个UDP包完整接收、0重传；展示视频PSNR约28.095dB，抽样LPIPS约0.2377。音频走独立TCP；视频发送限速1Mbps不包含音频与TCP的实际传输头。处理耗时448.3秒，属于离线演示。详细见[`results/loopback_metrics.json`](results/loopback_metrics.json)。

单片演示使用H264展示文件，每4帧抽1帧评估LPIPS，与上面的独立测试集不是同一数据或评测口径。没有上传动画原片、重建片或训练数据集。当前结果不代表720P、10%丢包、真实无线双机或实时24fps验收已经通过。
