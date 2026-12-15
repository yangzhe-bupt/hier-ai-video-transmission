# Hybrid V2 全量训练的感知质量候选版

基于仓库 9b6d399 的 P6 对接实验。此目录独立于 SCV1 和原双机入口，未替换正式权重。2026 年 12 月 15 日，仅记录 clean 阶段。loss 阶段尚未纳入本次交付。

## 结论

使用 YouTube UGC 720p 的 198 个训练视频遍历一轮，连续四帧为一组，29,478 次更新。8 个视频用于选择，24 个测试视频各取 12 个 GOP。基准是本地 72 视频训练的 Hybrid V2，不能把差值当作相对 SCV1 的增益。所有测试按相同画面和 P6 档位配对，基准为 UDP 回环，候选为内存丢包模拟。随机种子为 42，失解时的黑帧计入画质。

| 条件 | LPIPS 原版 → Clean ↓ | PSNR 原版 → Clean dB ↑ | 未达到 LPIPS < 0.6 的 GOP | 两版解码成功 | Clean 平均 kbps |
|---|---|---|---|---|---|
| 无丢包 | 0.4411 → 0.4175 | 21.23 → 21.02 | 47 → 24 | 288/288 | 550.4 |
| 5% | 0.4476 → 0.4235 | 21.09 → 20.89 | 50 → 25 | 287/288 | 604.9 |
| 10% | 0.4554 → 0.4317 | 20.23 → 20.07 | 52 → 27 | 286/288 | 621.2 |
| 每三组中一组连丢 3 包 | 0.4454 → 0.4218 | 21.17 → 20.97 | 47 → 26 | 288/288 | 598.4 |

峰值 960.64 kbps。码率按 24 fps 折算，计入纠删码、IPv4/UDP 包头、回传和 64 kbps 音频预留。未实传音频或验证实时吞吐。每个条件下均有 17/24 个视频的 LPIPS 改善，PSNR 均回退。EMA 的验证集无丢包 PSNR 下降 0.229 dB，超出 0.15 dB 容差。两份新候选均未通过保护条件，脚本仍按加权分选出 EMA。正式替换应等待补测。

## 运行

从仓库检出整个分支，保留顶层的“层次化自适应优化_20261214”目录。在本 README 所在目录使用 Python 3.11+ 和匹配的 PyTorch 与 torchvision 环境。先执行以下检查，不需要数据集、账号或 GPU。

```powershell
python -B verify_results.py
python -m pip install -r requirements.txt
python -B check.py
```

第一条仅用标准库核对权重与脚本散列、样本配对、训练覆盖和画质。第二条按需安装依赖。第三条用合成 GOP 在 CPU 校验权重、插值和 P6 分包往返。逐视频记录见 [paired.csv](results/paired.csv)。

## 对接

- [新版完整权重](weights/clean/best.pt) SHA256 为 c8faad8f79afb0198ae1a1c612ca2c16565a13cfd8ef28f1bd290c92598344f0。[原版](weights/parent/best.pt) 的 SHA256 为 7bbb8dad6a8c913cc6d2b4bc45edb11d3efb8fa78dcb89b6315995ff98a836f3。
- 输入为连续 4 帧 RGB，浮点范围 [0,1]，张量形状为 [4,3,720,1280]。非标准尺寸用 OpenCV 双三次缩放。内部工作尺寸 512×288。空间配置 spatial，6 位非线性压扩量化，未发送或丢失的值填 0.0。
- 基础层 [1,1,32,16,16]，增强层 [1,3,32,12,16]，可选择 0、8、16、24、32 通道。双方使用 P6 variant 3 与同一个检查点的 SHA256 生成版本标签。加载完整状态字典，严格检查键名和形状。具体接口见 check.py。CPU 合成自检使用独立测试会话，不直接与 SCV1 互通。
- [测试明细](results/test.json) 和 [基准明细](results/parent.json) 含对应的验证集标定曲线。避免套用 SCV1 的标定参数。

## 训练复核

保留原训练入口 train_ugc198_p6.py，按 data/plan.json 记录的散列核验。为减少与历史目录的依赖，配套代码提取了运行所需的函数，使用仓库内的队友模块，改用完整状态字典初始化，网盘认证改为环境变量或隐藏输入。未包含视频、个人凭据、优化器状态或本地缓存。原训练使用 PyTorch 2.6.0 CUDA 12.4，训练与诊断入口依赖 Windows 锁及 CUDA。

将 8 个验证和 24 个测试视频放在 UGC_CACHE 下，子目录及文件名见 data/sources.json 的 cache 与 name。训练视频会在 UGC_CACHE 的父目录递归查找，建议使用独立的数据集目录。缺少的训练集可从本人已授权的百度网盘 UGC_REMOTE 目录按名称提取，令牌由 UGC_BAIDU_TOKEN 或隐藏输入提供。请勿提交凭据。仅清理训练输出中专用的 stage 暂存目录。首次加载 LPIPS 可能需要下载 AlexNet。

```powershell
$env:UGC_CACHE='D:\Datasets\YouTube_UGC_robustness'
$env:UGC_OUT='D:\UGC198_reproduction'
$env:TORCH_HOME='D:\UGC198_reproduction\torch'
python -B train_ugc198_p6.py
python -B -u sweep_clean_dev.py --run
```

第一条 Python 命令只核对清单。第二条在验证集做逐阶段诊断和九档权重搜索，不训练。需要独立复训时执行 `python -B -u train_ugc198_p6.py --phase clean --run`。按本机缓存优先排列训练视频，新机器的缓存分布不同可能改变顺序，原始顺序可查 data/plan.json。训练输出与本目录的已发布权重分开。

## 后续实验

验证集逐阶段比较缩放、固定变换、发送端、6 位量化、接收端和 720p 细化模块，见 [诊断方案](diagnosis.md)。保留原模型的回退选项。候选目录不包含任何已验证的 loss 训练结论。
