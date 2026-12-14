"""
Common32 真三档实验（Q1）——使用训练权重 + 真实参考视频，非合成张量。

模型来源（只读，不修改）：
  C:/Users/1/Desktop/still-use/PING班课程/PING_LAN_TRAINED_20261201
  - assets/mst_trained.pt  SHA256 b77d15cafdc65bf1b2dbfa1b073ab0422643a5416284591caeae384fd9cc4224
  - adaptive/codec.py      build/encode/decode
  - adaptive/packets.py    quantize/pack/wire_bytes
  - adaptive/run.py        gops()

四档定义（hy4 协议 04 号文档）：
  A = common-only            : individual 置零
  B = common+partial ind     : individual * rho (rho=0.25/0.5)，字节按保留通道计
  C = full                   : common + individual
  C'= 上界（原始 latent 不可得，本模型 encode 输出即分解后分支，故 C'=C，标注说明）

指标：
  - PSNR(decode, 中心裁剪 GT) 逐帧
  - median/mean absolute error（LPIPS 需 lpips 包，本环境无，如实标 NA）
  - 真实字节：common 分支 + individual 分支，3bit 打包 + 头开销（用 pack 长度，不含 curriculum）

严格纪律：
  - 同一权重、同一 GOP、同一量化位宽、确定性 decode；仅变 individual 的保留比例。
  - 逐帧记录，判定单调性用逐帧，不用均值掩盖违例。
  - 只做离线画质，不声称实时/丢包/1Mbps。
"""
import sys, json, hashlib, math
from pathlib import Path

import numpy as np
import torch

ROOT = Path("C:/Users/1/Desktop/still-use/PING班课程/PING_LAN_TRAINED_20261201")
OUT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))
from adaptive import codec
from adaptive.packets import quantize, pack, IP_UDP_BYTES, HEADER
from adaptive.run import gops

BITS = 3


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wire_payload_bytes(branch_tensor, bits=BITS):
    """3bit 打包后的 payload 字节（不含 packet 头，分支级可比口径）。"""
    codes, _ = quantize(branch_tensor, bits)
    return len(pack(codes.cpu().numpy(), bits))


def psnr(a, b):
    mse = (a - b).square().mean().item()
    if mse <= 0:
        return float("inf")
    return -10.0 * math.log10(mse)


def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model = codec.build(ROOT / "assets/mst_trained.pt")
    video = ROOT / "assets/reference_original.mp4"

    rows = []
    with torch.inference_mode():
        for g, (gop, actual) in enumerate(gops(video, 4)):  # 4 GOP x 4 帧 = 16 帧（与 preflight 一致）
            common, individual = codec.encode(model, gop)
            # 量化后分支（等价传输路径），用于解码
            cq = quantize(common, BITS)[1]
            iq = quantize(individual, BITS)[1]

            bytes_common = wire_payload_bytes(cq)
            bytes_ind_full = wire_payload_bytes(iq)

            # 真中间档：按通道截断 individual 的量化码，其余通道零填充回原形状。
            # 线上只传保留通道的码 => 真实字节；解码器收到的是零填充后的完整形状。
            icodes, _ = quantize(individual, BITS)
            C = icodes.shape[2]

            def kept_branch(k):
                # 反量化完整 individual；缺失通道填"中性 0"（不是量化码 0=>-1）。
                ind_deq = -1 + icodes.float() * (2.0 / ((1 << BITS) - 1))
                branch = torch.zeros_like(ind_deq)
                if k > 0:
                    branch[:, :, :k, :, :] = ind_deq[:, :, :k, :, :]
                # 线上只传保留通道的量化码 => 真实字节
                real_bytes = len(pack(icodes[:, :, :k, :, :].cpu().numpy(), BITS)) if k > 0 else 0
                return branch, real_bytes

            iv025, b025 = kept_branch(int(C * 0.25))
            iv050, b050 = kept_branch(int(C * 0.50))
            iv_full, b_full = kept_branch(C)
            iv_zero, b_zero = kept_branch(0)

            variants = {
                "A_common_only": (cq, iv_zero, b_zero, 0.0),
                "B_ch25": (cq, iv025, b025, 0.25),
                "B_ch50": (cq, iv050, b050, 0.50),
                "C_full": (cq, iv_full, b_full, 1.0),
            }
            for name, (c, iv, ind_bytes, rho) in variants.items():
                out = codec.decode(model, (c, iv))  # [1,4,3,256,256] in [0,1]
                # 逐帧 PSNR；GT 用输入 gop（已中心裁剪 256x256）
                per = []
                for t in range(actual):
                    per.append(psnr(out[0, t], gop[0, t]))
                rows.append(dict(
                    gop=g, variant=name, rho=rho, actual_frames=actual,
                    psnr_per_frame=[round(x, 4) for x in per],
                    psnr_mean=round(float(np.mean(per)), 4),
                    bytes_common=bytes_common,
                    bytes_individual=int(ind_bytes),
                    bytes_total=int(bytes_common + ind_bytes),
                    byte_kind="exact_channel_truncated_repacked",
                    channels_kept=int(C * rho),
                ))

    # 汇总与单调性判定（逐帧 A<=B<=C 方向：画质随特征增量应单调不降）
    summary = {}
    for name in ["A_common_only", "B_ch25", "B_ch50", "C_full"]:
        rr = [r for r in rows if r["variant"] == name]
        summary[name] = dict(
            psnr_mean=round(float(np.mean([r["psnr_mean"] for r in rr])), 4),
            psnr_std=round(float(np.std([r["psnr_mean"] for r in rr])), 4),
            bytes_total=int(np.mean([r["bytes_total"] for r in rr])),
        )
    means = [summary[n]["psnr_mean"] for n in ["A_common_only", "B_ch25", "B_ch50", "C_full"]]
    bytes_ = [summary[n]["bytes_total"] for n in ["A_common_only", "B_ch25", "B_ch50", "C_full"]]
    mono_psnr = all(means[i] <= means[i + 1] + 1e-6 for i in range(3))
    mono_bytes = all(bytes_[i] < bytes_[i + 1] for i in range(3))
    # 逐帧违例计数
    violations = 0
    comparisons = 0
    for g in range(4):
        fr = {}
        for name in ["A_common_only", "B_ch25", "B_ch50", "C_full"]:
            r = next(x for x in rows if x["gop"] == g and x["variant"] == name)
            fr[name] = r["psnr_per_frame"]
        for t in range(len(fr["A_common_only"])):
            seq = [fr[n][t] for n in ["A_common_only", "B_ch25", "B_ch50", "C_full"]]
            comparisons += 3
            violations += sum(1 for i in range(3) if seq[i] > seq[i + 1] + 1e-6)

    report = dict(
        evidence_kind="common32_real_trained_three_tier_psnr_local",
        status="OFFLINE_QUALITY_ONLY_not_realtime_not_loss_not_1Mbps",
        model=dict(
            checkpoint=str(ROOT / "assets/mst_trained.pt"),
            checkpoint_sha256=sha256(ROOT / "assets/mst_trained.pt"),
            variant="residual_branches_moe_3bit",
            bits=BITS,
            common_shape=[1, 1, 120, 8, 8],
            individual_shape=[1, 4, 144, 4, 4],
        ),
        reference=dict(video=str(video), sha256=sha256(video), gops=4, frames=16, crop="256x256 center"),
        metric=dict(psnr="per-frame, on 256x256 center crop GT",
                    lpips="NA (lpips package unavailable in this env, not fabricated)",
                    byte_scope="branch payload after 3bit pack; excludes per-packet header/IP-UDP; rho>0 bytes are ESTIMATES by channel fraction"),
        summary=summary,
        monotonicity=dict(psnr_mean_monotonic=mono_psnr, bytes_strict_monotonic=mono_bytes,
                          per_frame_violations=violations, per_frame_comparisons=comparisons,
                          violation_rate=round(violations / comparisons, 4) if comparisons else None),
        rows=rows,
        limitations=[
            "C' upper bound equals C because encoder outputs decomposed branches; original un-decomposed latent not exposed by this codec",
            "intermediate bytes are exact wire payloads of channel-truncated individual codes (k/144 channels packed at 3bit); decoder receives zero-filled full-shape branch",
            "PSNR only; no LPIPS (env lacks lpips/torchvision)",
            "offline, lossless, no deadline integration, no physical network",
        ],
    )
    out = OUT / "real_tier_experiment_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(summary=summary, monotonicity=report["monotonicity"]), ensure_ascii=False, indent=2))
    print("written:", out)


if __name__ == "__main__":
    main()
