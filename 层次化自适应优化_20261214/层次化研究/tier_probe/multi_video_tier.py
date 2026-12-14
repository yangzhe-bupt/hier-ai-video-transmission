"""跨视频留出验证：3 独立视频 × 4 档，PSNR+SSIM+真字节，逐视频单调性。

视频源（只读）：
  V1 reference_original.mp4   （官方参考，已用于 real_tier_experiment）
  V2 PING_LAN_20261201/assets/sample.mp4
  V3 PING_PAW_6BIT/assets/check.mp4
均为本地已有素材；不联网、不修改原件。仅验证离线单调性，不声称实时/丢包/1Mbps。
"""
import sys, json, hashlib, math
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path("C:/Users/1/Desktop/still-use/PING班课程")
TRAINED = ROOT / "PING_LAN_TRAINED_20261201"
sys.path.insert(0, str(TRAINED))
from adaptive import codec
from adaptive.packets import quantize, pack
from adaptive.run import gops
from ssim_utils import ssim
from y4m_gops import y4m_gops

BITS = 3
# 注意：PING_PAW_6BIT/assets/check.mp4 与 reference_original.mp4 像素哈希完全相同
# （d6ad6864d574），是同一视频副本，已从留出集剔除。改用两个真正独立的 y4m。
MP4_VIDEOS = [
    TRAINED / "assets/reference_original.mp4",
    ROOT / "PING_LAN_20261201/assets/sample.mp4",
]
Y4M_VIDEOS = [
    ROOT / "tmp/codec_build_probe/public_sample/Johnny_raw_prefix_1s_20261016.y4m",
    ROOT / "tmp/codec_build_probe/public_sample/FourPeople_raw_prefix_5s.y4m",
]
VIDEOS = MP4_VIDEOS + Y4M_VIDEOS
NAMES = ["A_common_only", "B_ch25", "B_ch50", "C_full"]
FRACS = [0.0, 0.25, 0.50, 1.0]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def psnr(a, b):
    m = (a - b).square().mean().item()
    return float("inf") if m <= 0 else -10 * math.log10(m)


def main():
    torch.manual_seed(0); torch.set_num_threads(2)
    model = codec.build(TRAINED / "assets/mst_trained.pt")
    report = dict(
        evidence_kind="common32_cross_video_three_tier_offline",
        status="OFFLINE_ONLY_not_realtime_not_loss_not_1Mbps",
        checkpoint_sha256=sha(TRAINED / "assets/mst_trained.pt"),
        bits=BITS, videos=[], limitations=[
            "single seed (torch.manual_seed=0); >=5 seed not run",
            "no LPIPS (package unavailable)",
            "channel truncation uses first-k channels, not saliency-ranked",
            "offline, lossless, no deadline, no physical network",
        ],
    )
    for vid in VIDEOS:
        if not vid.exists():
            report["videos"].append(dict(video=str(vid), error="MISSING")); continue
        per_variant = {n: dict(psnr=[], ssim=[], bytes=[]) for n in NAMES}
        n_gop = 0
        is_y4m = vid.suffix == ".y4m"
        frame_iter = y4m_gops(vid, 3) if is_y4m else gops(vid, 3)  # 3 GOP x 4 帧
        with torch.inference_mode():
            for g, (gop, actual) in enumerate(frame_iter):
                common, individual = codec.encode(model, gop)
                cq = quantize(common, BITS)[1]
                icodes, _ = quantize(individual, BITS)
                C = icodes.shape[2]
                cbytes = len(pack(quantize(common, BITS)[0].cpu().numpy(), BITS))
                ind_deq = -1 + icodes.float() * (2.0 / ((1 << BITS) - 1))
                for name, frac in zip(NAMES, FRACS):
                    k = int(C * frac)
                    branch = torch.zeros_like(ind_deq)
                    if k > 0:
                        branch[:, :, :k, :, :] = ind_deq[:, :, :k, :, :]
                    ibytes = len(pack(icodes[:, :, :k, :, :].cpu().numpy(), BITS)) if k > 0 else 0
                    out = codec.decode(model, (cq, branch))
                    for t in range(actual):
                        per_variant[name]["psnr"].append(psnr(out[0, t], gop[0, t]))
                        per_variant[name]["ssim"].append(ssim(out[0, t], gop[0, t]))
                    per_variant[name]["bytes"].append(cbytes + ibytes)
                n_gop += 1
        summary = {}
        for n in NAMES:
            summary[n] = dict(
                psnr_mean=round(float(np.mean(per_variant[n]["psnr"])), 4),
                ssim_mean=round(float(np.mean(per_variant[n]["ssim"])), 5),
                bytes=int(per_variant[n]["bytes"][0]) if per_variant[n]["bytes"] else None,
                frames=len(per_variant[n]["psnr"]),
            )
        ps = [summary[n]["psnr_mean"] for n in NAMES]
        ss = [summary[n]["ssim_mean"] for n in NAMES]
        bs = [summary[n]["bytes"] for n in NAMES]
        report["videos"].append(dict(
            video=str(vid), sha256=sha(vid), gops=n_gop, summary=summary,
            psnr_monotonic=all(ps[i] <= ps[i+1] + 1e-6 for i in range(3)),
            ssim_monotonic=all(ss[i] <= ss[i+1] + 1e-9 for i in range(3)),
            bytes_strict=all(bs[i] < bs[i+1] for i in range(3)),
        ))
        print(vid.name, "gops", n_gop, "psnr", [round(x,3) for x in ps], "bytes", bs,
              "mono", all(ps[i] <= ps[i+1]+1e-6 for i in range(3)))
    out = HERE / "multi_video_tier_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("written:", out)


if __name__ == "__main__":
    main()
