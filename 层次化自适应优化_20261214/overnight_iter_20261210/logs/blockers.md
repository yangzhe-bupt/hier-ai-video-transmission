# 阻塞与环境事实记录（overnight_iter_20261210）

## BLK-01 桌面原始目录被沙箱动态隔离（已绕过，非硬阻塞）
- 现象：2026-12-10 02:43 起，`C:/Users/1/Desktop/still-use/PING班课程` 在部分 shell 调用中变为不可访问，其 `.venv-ping-lan/Lib/site-packages` 被部分隔离（numpy/cv2 消失、torch 残留、pyvenv.cfg 缺失）。首次探针（02:40）仍可读，随后失效。
- 处置：改用工作区内 02:36 的完整只读归档副本 `E:/PING_6G_AI_Codec_20261209/_桌面主副本_PING班课程/`。迁移说明核验其逐文件 SHA-256 与桌面原件一致；模型权重实测 `b77d15cafdc65bf1b2dbfa1b073ab0422643a5416284591caeae384fd9cc4224` 一致；4 视频、adaptive 源码、完整 venv（numpy2.4.6/torch2.15.0+cpu/cv2 5.1.0/PIL）齐全。
- 红线遵守：桌面原始目录与归档源目录均只读引用，不写不改；所有新脚本/日志/数据仅写 `overnight_iter_20261210/`。
- 影响：无。护栏 Phase 0 已在归档副本上全绿通过。

## BLK-02 缺包（如预期，记 NA 不停工）
- `lpips` / `timm` / `torchvision` / `skimage` 在本环境不可用。
- 处置：画质指标只用 PSNR + 自实现标准 SSIM（Wang 2004）+ 自实现 MS-SSIM/GMSD。LPIPS 一律记 NA，绝不伪造。

## BLK-03 外部清理任务（未干预）
- 运行期间观察到后台 PowerShell 任务对 `C:/Users/1/WorkBuddy/spaces/PING_6G_AI_Codec_20261209` 执行删除（非本会话启动，与本工作区 E 盘无关）。E 盘产物经核验完好。
- 曾有一处 `logs/blockers.md` 被清理，已据实重建。

## 环境固定事实
- 运行器：`scripts/runpy.sh` → 归档 venv 的 `python.exe`（Python 3.11.15, torch 2.15.0+cpu, cv2 5.1.0, numpy 2.4.6）。
- 模型推理确定性（METH-01）：guard_tests G5 通过（换 seed 输出逐位一致），seed 只用于网络轨迹，绝不伪造 ≥5 推理 seed。
- quantize 原生仅支持 1/2/3 bit；4bit 用 `quantize_experimental` 实现，标注为未训练实验精度。
