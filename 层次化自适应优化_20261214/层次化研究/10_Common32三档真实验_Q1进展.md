# Common32 真实三档实验与 Q1 进展（主模型执行 + hy4 判定）

> 时间：2026-12-09　突破：找到训练权重与完整模型，把此前"必须交队友 torch 环境"的 Q1 阻塞在本地解除。
> 结论先行：**Q1 = 部分证**。PSNR—码率档位在 4 个独立视频上严格单调、C 档吻合官方 preflight；但 SSIM 在 1/4 视频 12/12 帧系统性下降，"全指标画质严格单调"被反例推翻。

## 一、实验资产（全部本地可核验，只读桌面原件）

- 模型：`PING_LAN_TRAINED_20261201/assets/mst_trained.pt`，SHA256 `b77d15cafdc65bf1b2dbfa1b073ab0422643a5416284591caeae384fd9cc4224`。
- 结构（核验）：`common_extractor` → [1,1,120,8,8]；`individual_extractor` → [1,4,144,4,4]；`decode = spatial_decoder(temporal_decoder(common + upsample(individual)))`。这是团队**真正的 common/individual 双分支**，非 SEVC BL/EL。
- 官方 preflight（历史记录，本地核验存在）：`reference_psnr_db=21.27978527`，expected=21.27978531，feature/image max_diff=0.0，131 文件校验通过。曾由 Python 3.11.15 跑通；该环境已不存在，但本实验在 3.12+torch2.15 上复现同值。
- 环境事实：工作空间系统 Python 3.13 **无 torch**；桌面 `.venv-ping-lan`（3.12.13 + torch 2.15.0+cpu + cv2）可用；核心模型源码只依赖 torch，不依赖 timm/torchvision/lpips。timm 缺失只影响 SEVC 那条线。

## 二、真中间档构造（满足 hy4 04 号协议）

按通道截断 individual 的 3bit 量化码：只打包保留的 k/144 个通道得**真实线字节**；缺失通道在解码端零填充回完整形状，走同一解码器。k∈{0,36,72,144}。

- 自查修复一个 bug：初版把截断通道反量化值误置为 -1（量化码 0），使 A 档虚低至 14.81 dB；改为中性 0 后 A 恢复 19.21 dB。此修复过程本身说明"独立复验 A/B"的必要性。

## 三、主实验结果（16 帧，real_tier_experiment_report.json）

| 档 | PSNR(dB) | 真实线字节(3bit) |
|---|---|---|
| A common-only | 19.2089 | 2880 |
| B 25% 通道(36/144) | 19.6135 | 3744 |
| B 50% 通道(72/144) | 20.2290 | 4608 |
| C full | 21.2799 | 6336 |

逐帧 48 次相邻比较 **0 违例**；字节严格单调；C 档 21.2799 吻合官方 preflight 21.27978（锚点，证明实验路径正确）。

## 四、跨 4 个独立视频（multi_video_tier_report.json，每视频 3 GOP×4 帧）

| 视频 | PSNR A→B25→B50→C | PSNR 单调 | 字节严格 |
|---|---|---|---|
| reference_original.mp4 | 19.212→19.634→20.235→21.276 | ✓ | ✓ |
| sample.mp4 | 17.433→19.228→20.261→22.140 | ✓ | ✓ |
| Johnny.y4m（留出） | 19.140→20.671→21.958→24.499 | ✓ | ✓ |
| FourPeople.y4m（留出） | 20.574→21.604→22.675→24.477 | ✓ | ✓ |

反伪证：`check.mp4` 与 `reference_original.mp4` 像素哈希完全相同（d6ad6864d574），是副本，已从留出集剔除，改用两个真独立 y4m。

## 五、关键反例：SSIM 不单调（hy4 已判）

自实现标准 SSIM（Wang 2004，11×11 高斯窗 σ=1.5；自检自比对=1.0、加噪=0.946；无 skimage 依赖，代码 `ssim_utils.py`）。

- reference_original.mp4：SSIM A=0.58556 → B25=**0.56292**（下降）→ B50=0.59232 → C=0.62587。逐帧定位 **12/12 帧全部在 A→B25 下降**，非噪声。
- 其余三视频 SSIM 单调 ✓。
- hy4 解读：PSNR 测全局 MSE、SSIM 测局部结构；k=0→36 时全局 MSE 下降但局部结构统计位移，属典型 PSNR/SSIM 分歧（机制为假设）。它把"三档单调"从普适硬判据降为**限 PSNR 维度、内容相关**的限定结论；SSIM 只是单一代理，不等于人眼必然变差。

## 六、≥5 seed 的诚实处理（主模型发现）

固定输入下，torch.manual_seed ∈ {0,1,42,123} 的模型输出**逐位相同**（out_pixel=0.49877432 全部一致）。即：本模型是确定性推理，**换随机种子不产生统计变异，是假维度**。真实变异来自内容（已用 4 个独立视频）与通道选择。故不伪造"5 seed"；hy4 要的多种子应改为"多内容 + 多通道排序"验证。

## 七、Q1 判定（hy4）

- **成立（离线已证，限本模型）**：PSNR 三档严格单调、字节严格单调、跨 4 独立视频稳定、C 档锚定 preflight 一致。
- **被反例推翻**："全指标/感知画质严格单调"——SSIM 在 1/4 视频系统性下降。
- **未覆盖**：真实 LPIPS（环境无包）、显著度选通道、真实网络/丢包/deadline/1Mbps/实时。
- **整体维持"部分证"**，不升"离线已证"，不降"未证"。

## 八、对外口径（hy4 定稿文案）

> Q1：部分证。PSNR 与码率在 4 个独立视频上严格单调、C 档与官方 preflight 一致（离线、限本模型）；但 SSIM 在 1/4 视频（reference_original，12/12 帧）A→B25 系统性下降，感知单调性存在反例。对外仅称"PSNR—码率档位可控"，不宣称"全指标画质严格单调"。

## 九、下一步（hy4 给蒋立果）

按**显著度**重排 individual 通道（当前按索引截断，可能是反例根因）重测 B25 的 SSIM/LPIPS，判定该反例是索引截断伪影还是固有缺陷，再定对外口径。

## 十、交付文件

`tier_probe/`：`real_tier_experiment.py`/`.json`、`multi_video_tier.py`/`.json`、`ssim_utils.py`、`y4m_gops.py`、`tier_probe.py`/测试、`v1_feature_domain_report.json`。
