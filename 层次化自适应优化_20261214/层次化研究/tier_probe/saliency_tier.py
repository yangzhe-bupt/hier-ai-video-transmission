"""显著度排序通道 vs 索引排序通道：判定 SSIM 反例是否为索引截断伪影。

显著度准则：对每个 individual 通道（dim=2, 144 个），按全 GOP 的 L2 范数
（能量）降序排序，优先保留能量大的通道。这是可解释、可复现的一阶准则；
不等于最优学习式显著度，但足以检验"按索引截断是否人为制造反例"。

对照：
  - index  : 保留前 k 个（原实验口径）
  - saliency: 保留能量最大的 k 个
两档都在 same 4 视频上测 PSNR/SSIM，看 reference_original 的 A→B25 SSIM 下降是否消失。
"""
import sys, json, hashlib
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
from y4m_gops import y4m_gops
from ssim_utils import ssim
import math

BITS = 3
VIDEOS = [
    ("reference", TRAINED / "assets/reference_original.mp4"),
    ("sample", ROOT / "PING_LAN_20261201/assets/sample.mp4"),
    ("Johnny", ROOT / "tmp/codec_build_probe/public_sample/Johnny_raw_prefix_1s_20261016.y4m"),
    ("FourPeople", ROOT / "tmp/codec_build_probe/public_sample/FourPeople_raw_prefix_5s.y4m"),
]


def psnr(a, b):
    m = (a - b).square().mean().item()
    return float("inf") if m <= 0 else -10 * math.log10(m)


def channel_energy(icodes):
    # icodes: [1,4,C,h,w]，按 dim=2 通道求均方能量
    return icodes.float().square().mean(dim=(0, 1, 3, 4))  # [C]


def main():
    torch.manual_seed(0); torch.set_num_threads(2)
    model = codec.build(TRAINED / "assets/mst_trained.pt")
    out = dict(evidence_kind="saliency_vs_index_channel_tier", status="OFFLINE_ONLY",
               videos=[])
    for vname, vid in VIDEOS:
        it = y4m_gops(vid, 3) if vid.suffix == ".y4m" else gops(vid, 3)
        res = {order: {k: dict(psnr=[], ssim=[]) for k in (0, 36, 72, 144)}
               for order in ("index", "saliency")}
        with torch.inference_mode():
            for g, (gop, actual) in enumerate(it):
                common, individual = codec.encode(model, gop)
                cq = quantize(common, BITS)[1]
                icodes, _ = quantize(individual, BITS)
                C = icodes.shape[2]
                energy = channel_energy(icodes)
                sal_order = torch.argsort(energy, descending=True)
                idx_order = torch.arange(C)
                for order, order_tensor in (("index", idx_order), ("saliency", sal_order)):
                    for k in (0, 36, 72, 144):
                        # 缺失通道填中性 0（不是量化码 0=>-1）；与 multi_video_tier 同口径
                        branch = torch.zeros_like(icodes, dtype=torch.float32)
                        if k > 0:
                            ch = order_tensor[:k]
                            branch[:, :, ch, :, :] = -1 + icodes[:, :, ch, :, :].float() * (2.0 / ((1 << BITS) - 1))
                        out_img = codec.decode(model, (cq, branch))
                        for t in range(actual):
                            res[order][k]["psnr"].append(psnr(out_img[0, t], gop[0, t]))
                            res[order][k]["ssim"].append(ssim(out_img[0, t], gop[0, t]))
        summ = {}
        for order in ("index", "saliency"):
            summ[order] = {}
            for k in (0, 36, 72, 144):
                summ[order][k] = dict(
                    psnr=round(float(np.mean(res[order][k]["psnr"])), 4),
                    ssim=round(float(np.mean(res[order][k]["ssim"])), 5),
                )
        ps_idx = [summ["index"][k]["psnr"] for k in (0, 36, 72, 144)]
        ps_sal = [summ["saliency"][k]["psnr"] for k in (0, 36, 72, 144)]
        ss_idx = [summ["index"][k]["ssim"] for k in (0, 36, 72, 144)]
        ss_sal = [summ["saliency"][k]["ssim"] for k in (0, 36, 72, 144)]
        mono = lambda a, tol: all(a[i] <= a[i+1] + tol for i in range(3))
        out["videos"].append(dict(
            video=vname, summary=summ,
            psnr_mono_index=mono(ps_idx, 1e-6), psnr_mono_saliency=mono(ps_sal, 1e-6),
            ssim_mono_index=mono(ss_idx, 1e-9), ssim_mono_saliency=mono(ss_sal, 1e-9),
        ))
        print(f"{vname:14} SSIM index={ss_idx} mono={mono(ss_idx,1e-9)} | saliency={ss_sal} mono={mono(ss_sal,1e-9)}")
    p = HERE / "saliency_tier_report.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("written:", p)


if __name__ == "__main__":
    main()
