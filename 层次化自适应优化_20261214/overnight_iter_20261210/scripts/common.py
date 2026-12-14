"""overnight_iter_20261210 共享工具：视频/模型/编解码/指标/字节口径。

所有路径只读指向桌面原始目录；本模块不写桌面。证据纪律：
- METH-01: 模型确定性推理，seed 不是变异维度；随机种子只用于网络轨迹。
- METH-02: 中间档缺失通道反量化后填中性 0（不是量化码 0=>-1）。
- Q1-03: 仅 4 个独立视频；check.mp4 与 reference 同哈希，必须剔除。
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

# 资源根：使用工作区内 02:36 的完整只读归档副本。
# 桌面原始目录 C:/Users/1/Desktop/still-use/PING班课程 被沙箱动态隔离（只读保护），
# 归档副本与其逐文件 SHA-256 一致（见 00_START_HERE/迁移说明_20261210.md），
# 且模型权重实测 b77d15ca... 一致，故作为唯一可信只读数据源。绝不修改任何源目录。
DESKTOP = Path("E:/PING_6G_AI_Codec_20261209/_桌面主副本_PING班课程")
TRAINED = DESKTOP / "PING_LAN_TRAINED_20261201"
CHECKPOINT = TRAINED / "assets/mst_trained.pt"
WORKSPACE = Path("E:/PING_6G_AI_Codec_20261209")
BASE = WORKSPACE / "overnight_iter_20261210"
HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(TRAINED))
sys.path.insert(0, str(WORKSPACE / "层次化研究" / "tier_probe"))
from adaptive import codec  # noqa: E402
from adaptive.packets import quantize, pack, HEADER, IP_UDP_BYTES  # noqa: E402
from adaptive.run import gops  # noqa: E402
from ssim_utils import ssim  # noqa: E402
from y4m_gops import y4m_gops  # noqa: E402

BITS = 3
LEVELS = (1 << BITS) - 1
STEP = 2.0 / LEVELS

# 唯一的 4 个独立视频（Q1-03）
VIDEOS = {
    "reference": TRAINED / "assets/reference_original.mp4",
    "sample": DESKTOP / "PING_LAN_20261201/assets/sample.mp4",
    "Johnny": DESKTOP / "tmp/codec_build_probe/public_sample/Johnny_raw_prefix_1s_20261016.y4m",
    "FourPeople": DESKTOP / "tmp/codec_build_probe/public_sample/FourPeople_raw_prefix_5s.y4m",
}
HOLDOUT = ("Johnny", "FourPeople")
TRAINSET = ("reference", "sample")
# 明确禁止作为独立视频
FORBIDDEN_DUP = DESKTOP / "PING_PAW_6BIT/assets/check.mp4"

EXPECTED_CKPT_SHA = "b77d15cafdc65bf1b2dbfa1b073ab0422643a5416284591caeae384fd9cc4224"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_model():
    return codec.build(CHECKPOINT)


def iter_gops(name: str, count: int = 3):
    path = VIDEOS[name]
    return y4m_gops(path, count) if path.suffix == ".y4m" else gops(path, count)


def video_pixel_sha(name: str | Path, count: int = 4) -> str:
    """解码后中心裁剪 256x256 RGB uint8 逐帧拼接的像素哈希（区别于文件哈希）。"""
    path = Path(name) if not isinstance(name, str) or name not in VIDEOS else VIDEOS[name]
    chunks = []
    if path.suffix == ".y4m":
        for gop, actual in y4m_gops(path, count):
            for t in range(actual):
                chunks.append((gop[0, t].numpy() * 255).round().astype(np.uint8).tobytes())
    else:
        import cv2
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video: {path}")
        try:
            for _ in range(count * 4):
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                top, left = (h - 256) // 2, (w - 256) // 2
                rgb = cv2.cvtColor(frame[top:top + 256, left:left + 256],
                                   cv2.COLOR_BGR2RGB)
                chunks.append(rgb.tobytes())
        finally:
            cap.release()
    if not chunks:
        raise RuntimeError(f"no pixels decoded from {path}")
    return hashlib.sha256(b"".join(chunks)).hexdigest()


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    m = (a - b).square().mean().item()
    return float("inf") if m <= 0 else -10.0 * math.log10(m)


def quantize_experimental(x: torch.Tensor, bits: int):
    """与 packets.quantize 同语义的量化，额外支持 bits=4（实验性、未训练精度）。

    原生 packets.quantize 仅支持 1/2/3。此处 step=2/(2^bits-1)，
    codes=round((clamp(-1,1)+1)/step)，与 3bit 完全等价（已自检）。
    4bit 仅作 RD 上界参考，模型未在 4bit 训练，禁止当作可交付画质。
    """
    if bits not in (1, 2, 3, 4):
        raise ValueError("bits must be in 1..4")
    if bits <= 3:
        return quantize(x, bits)
    level = (1 << bits) - 1
    step = 2.0 / level
    codes = torch.round((x.clamp(-1, 1) + 1) / step).to(torch.uint8)
    return codes, -1 + codes.to(x.dtype) * step


def dequant_neutral(codes: torch.Tensor, bits: int = BITS) -> torch.Tensor:
    """反量化；缺失通道由调用方填 0（中性），不是量化码 0 对应的 -1。"""
    level = (1 << bits) - 1
    return -1.0 + codes.float() * (2.0 / level)


def pack_bytes(codes: torch.Tensor, bits: int = BITS) -> int:
    return len(pack(codes.cpu().numpy(), bits))


def encode_frame(model, gop: torch.Tensor, bits: int = BITS):
    """返回 common 反量化张量 / individual 量化码 / 各分支真实打包字节。"""
    common, individual = codec.encode(model, gop)
    codes_c, cq = quantize_experimental(common, bits)
    icodes, _ = quantize_experimental(individual, bits)
    return cq, icodes, pack_bytes(codes_c, bits)


def build_branch(icodes: torch.Tensor, order: list[int] | np.ndarray,
                 k: int, bits: int = BITS) -> torch.Tensor:
    """METH-02 正确口径：按给定通道顺序保留前 k 个，缺失通道反量化后填中性 0。"""
    branch = torch.zeros_like(icodes, dtype=torch.float32)
    if k <= 0:
        return branch
    ch = torch.as_tensor(list(order)[:k], dtype=torch.long)
    branch[:, :, ch, :, :] = dequant_neutral(icodes[:, :, ch, :, :], bits)
    return branch


def build_branch_wrong(icodes: torch.Tensor, order: list[int] | np.ndarray,
                       k: int, bits: int = BITS) -> torch.Tensor:
    """METH-02 错误口径复现（仅护栏反例自检）：缺失通道填量化码 0=>-1。禁止用于实验。"""
    codes = torch.zeros_like(icodes)
    if k > 0:
        ch = torch.as_tensor(list(order)[:k], dtype=torch.long)
        codes[:, :, ch, :, :] = icodes[:, :, ch, :, :]
    return dequant_neutral(codes, bits)  # 缺失通道 0 -> -1


def decode_to_frames(model, cq: torch.Tensor, branch: torch.Tensor, actual: int):
    out = codec.decode(model, (cq, branch))
    return [out[0, t] for t in range(actual)]


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json(path: Path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_jsonl(path: Path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
