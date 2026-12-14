"""三档语义特征分解与单调性诊断（离线、numpy-only、无解码器/无画质主张）。

对应 Common32 public/individual 基线（compression_module_checklist.md §3）：
    public      = mean(Z, axis=T, keepdims)
    individual  = Z - public
    individual 空间维 avg_pool2d(downsample_factor=2, 默认 2)
逆变换：
    public 广播回 T；individual 双线性插值回 H,W；相加得到重建 Z_hat。

三档定义（本模块唯一权威口径）：
    tier0 = common-only                    -> public broadcast（不传 individual）
    tier1 = common + partial individual   -> 只传前一半 C 通道的 individual，其余置零
    tier2 = full                           -> 传全部 C 通道的 individual

“partial” 必须体现在实际传输字节上，而不是把完整 individual 乘一个 alpha；
后者仍需发送全部张量，是伪“部分”。partial_channels 默认 C//2。

重要边界：
- 本机只有 numpy，没有 torch/lpips，不能调用视频解码器，不能计算 LPIPS/PSNR。
- 本模块只计算特征域的重建误差（MSE、相对 Frobenius 误差）和档位间单调性，
  属于"表示层机制自检"，不是画质证据，不是 Q1 证明。
- 输入样例 feature_sample_v1.pt 的 model_status 是 untrained_patch_embedding_downsample；
  即使特征域单调，也完全不能外推到已训练模型的画质。
- 若要形成 Q1 证据，必须用已训练权重导出真实特征，接杨哲解码器输出 RGB，再算 LPIPS。
"""

from __future__ import annotations

import json
import math
import struct
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "tier-probe-v0"
ALLOWED_ALPHA = (0.0, 0.5, 1.0)  # tier0/tier1/tier2 的 individual 权重


def load_v1_feature(path: Path, expected_shape=(1, 4, 24, 32, 32)) -> dict[str, Any]:
    """从 torch.save 的 zip 中仅取元数据与 raw float32 张量，不依赖 torch。"""
    if not zipfile.is_zipfile(path):
        raise ValueError("not a torch zip archive")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        data_pkl = [name for name in names if name.endswith("/data.pkl")]
        if not data_pkl:
            raise ValueError("missing data.pkl")
        raw = archive.read(data_pkl[0]).decode("utf-8", errors="ignore")
        # 仅做安全文本核验，不执行 pickle。
        required = ("interface_version", "v1", "layout", "BTCHW", "features",
                    "FloatStorage")
        if any(token not in raw for token in required):
            raise ValueError("unexpected v1 feature metadata")
        candidates = [name for name in names if "/data/" in name and name != data_pkl[0]]
        if len(candidates) != 1:
            raise ValueError("expected exactly one raw tensor storage")
        buffer = archive.read(candidates[0])
    count = math.prod(expected_shape)
    if len(buffer) != count * 4:
        raise ValueError(f"tensor byte count {len(buffer)} != {count} float32")
    features = np.frombuffer(buffer, dtype="<f4").reshape(expected_shape).astype(np.float64)
    if not np.all(np.isfinite(features)):
        raise ValueError("non-finite feature values")
    return {
        "interface_version": "v1",
        "layout": "BTCHW",
        "shape": expected_shape,
        "dtype_in_file": "float32",
        "features": features,
    }


def avg_pool2d_last_two(array: np.ndarray, factor: int = 2) -> np.ndarray:
    """对最后两维做无重叠平均池化；H,W 必须能被 factor 整除。"""
    if factor < 1 or array.ndim < 2:
        raise ValueError("invalid pool factor or shape")
    height, width = array.shape[-2:]
    if height % factor or width % factor:
        raise ValueError("H/W not divisible by downsample factor")
    reshaped = array.reshape(*array.shape[:-2], height // factor, factor, width // factor, factor)
    return reshaped.mean(axis=(-1, -3))


def bilinear_upsample(array: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """对最后两维做对齐双线性插值（与 PyTorch align_corners=False 行为一致）。"""
    source_h, source_w = array.shape[-2:]
    if source_h < 1 or source_w < 1 or target_h < 1 or target_w < 1:
        raise ValueError("invalid upsample shape")
    y = (np.arange(target_h, dtype=np.float64) + 0.5) * source_h / target_h - 0.5
    x = (np.arange(target_w, dtype=np.float64) + 0.5) * source_w / target_w - 0.5
    y = np.clip(y, 0, source_h - 1)
    x = np.clip(x, 0, source_w - 1)
    y0 = np.floor(y).astype(int)
    x0 = np.floor(x).astype(int)
    y1 = np.clip(y0 + 1, 0, source_h - 1)
    x1 = np.clip(x0 + 1, 0, source_w - 1)
    wy = y - y0
    wx = x - x0
    # 显式四维索引，避免广播歧义。
    ia = array[..., y0[:, None], x0[None, :]]
    ib = array[..., y0[:, None], x1[None, :]]
    ic = array[..., y1[:, None], x0[None, :]]
    id_ = array[..., y1[:, None], x1[None, :]]
    wa = (1 - wy)[:, None] * (1 - wx)[None, :]
    wb = (1 - wy)[:, None] * wx[None, :]
    wc = wy[:, None] * (1 - wx)[None, :]
    wd = wy[:, None] * wx[None, :]
    return ia * wa + ib * wb + ic * wc + id_ * wd


def decompose(features: np.ndarray, factor: int = 2) -> dict[str, np.ndarray]:
    """按压缩模块清单 §3 做 public/individual 分解（T 维平均）。"""
    if features.ndim != 5:
        raise ValueError("features must be BTCHW 5-D")
    public = features.mean(axis=1, keepdims=True)
    individual_full = features - public
    individual_down = avg_pool2d_last_two(individual_full, factor)
    return {"public": public, "individual_full": individual_full,
            "individual_down": individual_down}


def partial_individual(individual_down: np.ndarray, channel_fraction: float) -> np.ndarray:
    """只保留前 floor(C*fraction) 个通道，其余置零；返回张量与真实保留通道数。"""
    if not 0 <= channel_fraction <= 1:
        raise ValueError("channel_fraction must be within [0,1]")
    channels = individual_down.shape[2]
    kept = int(math.floor(channels * channel_fraction))
    truncated = np.zeros_like(individual_down)
    truncated[:, :, :kept] = individual_down[:, :, :kept]
    return truncated, kept


def reconstruct(parts: dict[str, np.ndarray], channel_fraction: float) -> np.ndarray:
    """public 广播 + 上采样(部分 individual 通道)。channel_fraction∈{0,0.5,1}。"""
    if channel_fraction not in ALLOWED_ALPHA:
        raise ValueError("channel_fraction must be one of 0.0/0.5/1.0")
    public = parts["public"]
    shape = parts["individual_full"].shape
    broadcast_public = np.broadcast_to(public, shape)
    if channel_fraction == 0:
        return broadcast_public.copy()
    truncated, _ = partial_individual(parts["individual_down"], channel_fraction)
    return broadcast_public + bilinear_upsample(truncated, shape[-2], shape[-1])


def feature_error(reference: np.ndarray, reconstructed: np.ndarray) -> dict[str, float]:
    """特征域误差（仅表示层机制自检，不是画质）。"""
    diff = reference - reconstructed
    mse = float(np.mean(diff ** 2))
    ref_energy = float(np.mean(reference ** 2))
    rel = math.sqrt(mse / ref_energy) if ref_energy > 0 else math.inf
    return {"mse": mse, "relative_frobenius": rel}


def probe(features: np.ndarray, factor: int = 2) -> dict[str, Any]:
    """产出三档特征域诊断报告；不调用解码器，不产出画质结论。"""
    parts = decompose(features, factor)
    tiers = {}
    for name, fraction in (("tier0_common_only", 0.0),
                           ("tier1_common_partial", 0.5),
                           ("tier2_full", 1.0)):
        rebuilt = reconstruct(parts, fraction)
        kept_channels = 0 if fraction == 0 else partial_individual(
            parts["individual_down"], fraction)[1]
        ind_shape = parts["individual_down"].shape
        tiers[name] = {
            "channel_fraction": fraction,
            "individual_channels_kept": kept_channels,
            "error": feature_error(features, rebuilt),
            "payload_float32_bytes": (
                math.prod(parts["public"].shape) * 4
                + kept_channels * ind_shape[0] * ind_shape[1]
                * ind_shape[3] * ind_shape[4] * 4
            ),
        }
    errs = [tiers[n]["error"]["mse"] for n in tiers]
    payloads = [tiers[n]["payload_float32_bytes"] for n in tiers]
    monotone_error_nonincreasing = errs[0] >= errs[1] >= errs[2]
    monotone_payload_nondecreasing = payloads[0] <= payloads[1] <= payloads[2]
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_kind": "feature_domain_tier_mechanism_selfcheck_no_decoder_no_quality",
        "shape": list(features.shape),
        "downsample_factor": factor,
        "tiers": tiers,
        "checks": {
            "tier_error_monotone_nonincreasing": monotone_error_nonincreasing,
            "tier_payload_monotone_nondecreasing": monotone_payload_nondecreasing,
        },
        "passed": monotone_error_nonincreasing and monotone_payload_nondecreasing,
        "limitations": [
            "feature-domain errors only; no RGB decoder, no LPIPS/PSNR",
            "v1 sample features come from an untrained patch-embedding/downsample model",
            "byte counts are uncompressed float32 tensor payload, not wire bytes",
            "does not prove independent video decodability or Common32 hierarchy",
        ],
    }


def main() -> None:
    if len(sys.argv) != 3:
        print("usage: python tier_probe.py FEATURE.pt OUT.json", file=sys.stderr)
        raise SystemExit(2)
    source = Path(sys.argv[1])
    output = Path(sys.argv[2])
    if output.exists():
        print(f"refusing to overwrite {output}", file=sys.stderr)
        raise SystemExit(3)
    sample = load_v1_feature(source)
    report = probe(sample["features"])
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "checks": report["checks"],
                      "tiers": {k: v["error"] for k, v in report["tiers"].items()}},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
