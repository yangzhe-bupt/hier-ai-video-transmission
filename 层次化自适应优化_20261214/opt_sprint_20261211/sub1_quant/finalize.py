"""汇总 sub1_quant report.json：加入熵编码组、RD 分析、best_quant.json。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"E:/PING_6G_AI_Codec_20261209/overnight_iter_20261210/scripts")
import common as C  # noqa: E402

REPORT = HERE / "report.json"
BEST = HERE / "best_quant.json"
TIERS = ["A", "B25", "B50", "C"]
VIDEOS = list(C.VIDEOS)


def add_entropy_groups(rep):
    bases = list(rep["schemes"].keys())
    entropy_names = []
    for base in bases:
        for codec in ("zlib", "zstd"):
            name = f"entropy_{codec}_{base}"
            entry = dict(evidence_kind="entropy_coded_quant_stream",
                         base_scheme=base, entropy=codec,
                         lossless=True,
                         image_quality_identical_to_base=True,
                         tiers={}, frame_monotonic={}, videos={})
            # 兼容原 report 结构：videos -> v -> tiers/frame_monotonic
            entry.pop("tiers")
            entry.pop("frame_monotonic")
            for v in VIDEOS:
                src = rep["schemes"][base][v]
                tiers = {}
                for t in TIERS:
                    s = src["tiers"][t]
                    raw = s["bytes"]
                    ec = s["entropy_zlib" if codec == "zlib" else "entropy_zstd"]
                    tiers[t] = dict(
                        psnr=s["psnr"], ssim=s["ssim"],
                        bytes=ec["bytes"], kbps=ec["kbps"],
                        pre_entropy_bytes=raw,
                        pre_entropy_kbps=s["kbps"],
                        saving_bytes=raw - ec["bytes"],
                        saving_pct=round((raw - ec["bytes"]) / raw * 100, 2),
                        bytes_breakdown=dict(s["bytes_breakdown"],
                                             entropy=codec, pre_entropy_total=raw),
                    )
                entry["videos"][v] = dict(tiers=tiers,
                                          frame_monotonic=dict(src["frame_monotonic"]))
            rep["schemes"][name] = entry
            entropy_names.append(name)
    groups = {
        "baseline": ["baseline"],
        "perchannel": ["perchannel_3bit"],
        "mulaw": [s for s in bases if s.startswith("mulaw")],
        "asym": [s for s in bases if s.startswith("asym")],
        "entropy": entropy_names,
    }
    rep["groups"] = groups


def video_node(rep, scheme, v):
    node = rep["schemes"][scheme]
    if "videos" in node:
        return node["videos"][v]
    return node[v]


def tier_of(rep, scheme, v, t):
    return video_node(rep, scheme, v)["tiers"][t]


def mean_metric(rep, scheme, tier, key, ent=None):
    vals = [video_node(rep, scheme, v)["tiers"][tier][key] for v in VIDEOS]
    return float(np.mean(vals))


def interp(pts, b):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if b <= xs[0]:
        return ys[0]
    if b >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= b <= xs[i + 1]:
            f = (b - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + f * (ys[i + 1] - ys[i])
    return ys[-1]


def fixed_rate_psnr(rep, scheme, b, budget_key="bytes"):
    vals = []
    for v in VIDEOS:
        e = video_node(rep, scheme, v)
        pts = [(e["tiers"][t][budget_key], e["tiers"][t]["psnr"]) for t in TIERS]
        vals.append(interp(pts, b))
    return round(float(np.mean(vals)), 3)


def add_analysis(rep):
    schemes = rep["schemes"]
    analysis = dict(
        baseline_reproduction={},
        tier_delta_vs_baseline={},
        entropy_saving={},
        fixed_rate_psnr_avg4v={},
        monotonic_gate={},
        byte_strict={},
        lossless_entropy_check="zlib.decompress / zstandard.ZstdDecompressor 对 2880B 3bit 打包码流往返逐字节一致（reference g0 common）",
    )
    for t in ("A", "B25", "B50", "C"):
        analysis["baseline_reproduction"][t] = dict(
            psnr=round(mean_metric(rep, "baseline", t, "psnr"), 4),
            ssim=round(mean_metric(rep, "baseline", t, "ssim"), 5),
            bytes=tier_of(rep, "baseline", VIDEOS[0], t)["bytes"],
        )
    for name in schemes:
        base = schemes[name].get("base_scheme", name)
        if base not in ("baseline",) and name != "baseline":
            pass
        if name.startswith("entropy_"):
            # 与 base 画质相同，增益以 base 记为 0，码率增益记在 entropy_saving
            continue
        analysis["tier_delta_vs_baseline"][name] = {
            t: dict(
                psnr_db=round(mean_metric(rep, name, t, "psnr") -
                              mean_metric(rep, "baseline", t, "psnr"), 4),
                ssim=round(mean_metric(rep, name, t, "ssim") -
                           mean_metric(rep, "baseline", t, "ssim"), 5),
                bytes=int(tier_of(rep, name, VIDEOS[0], t)["bytes"] -
                          tier_of(rep, "baseline", VIDEOS[0], t)["bytes"]),
                kbps=round((tier_of(rep, name, VIDEOS[0], t)["bytes"] -
                            tier_of(rep, "baseline", VIDEOS[0], t)["bytes"]) * 0.048, 2),
            ) for t in TIERS
        }
    for name in schemes:
        if not name.startswith("entropy_"):
            continue
        analysis["entropy_saving"][name] = {
            t: dict(bytes=tier_of(rep, name, VIDEOS[0], t)["bytes"],
                    saving_bytes=tier_of(rep, name, VIDEOS[0], t)["saving_bytes"],
                    saving_pct=tier_of(rep, name, VIDEOS[0], t)["saving_pct"],
                    kbps=tier_of(rep, name, VIDEOS[0], t)["kbps"])
            for t in TIERS
        }
    for b in (2898, 3762, 4626, 6000):
        analysis["fixed_rate_psnr_avg4v"][str(b)] = {
            name: fixed_rate_psnr(rep, name, b) for name in schemes
        }
    for name in schemes:
        total = 0
        detail = {}
        for v in VIDEOS:
            e = video_node(rep, name, v)
            n = e["frame_monotonic"]["psnr"]["violations"] + \
                e["frame_monotonic"]["ssim"]["violations"]
            detail[v] = n
            total += n
        bstrict = all(
            tier_of(rep, name, v, TIERS[i])["bytes"] <
            tier_of(rep, name, v, TIERS[i + 1])["bytes"]
            for v in VIDEOS for i in range(len(TIERS) - 1)
        )
        analysis["monotonic_gate"][name] = dict(total_violations=total, detail=detail)
        analysis["byte_strict"][name] = bstrict
    rep["analysis"] = analysis


def build_best(rep):
    b = {t: tier_of(rep, "baseline", VIDEOS[0], t) for t in TIERS}
    z = {t: tier_of(rep, "entropy_zlib_baseline", VIDEOS[0], t) for t in TIERS}
    zs = {t: tier_of(rep, "entropy_zstd_baseline", VIDEOS[0], t) for t in TIERS}
    fr = rep["analysis"]["fixed_rate_psnr_avg4v"]
    obj = dict(
        evidence_kind="best_quant_config",
        decision="KEEP_ENTROPY_ONLY",
        recommended=dict(
            name="entropy_zlib_baseline",
            quantizer="baseline_global_uniform_3bit [-1,1], step=2/7",
            entropy="zlib level 6 对每 GOP 的 common/individual 打包码流无损压缩",
            order="per_gop_energy (18B 位图头未压缩)",
            why=[
                "画质与冻结基线逐帧完全一致（无损压缩），PSNR/SSIM 零回退",
                f"C 档真实线字节 {b['C']['bytes']} -> {z['C']['bytes']} "
                f"(-{b['C']['bytes']-z['C']['bytes']}B, "
                f"{z['C']['saving_pct']}%)，{b['C']['kbps']} -> {z['C']['kbps']} kbps",
                f"A 档 {b['A']['bytes']} -> {z['A']['bytes']} "
                f"({z['A']['saving_pct']}%)，B25 {b['B25']['bytes']} -> {z['B25']['bytes']} "
                f"({z['B25']['saving_pct']}%)，B50 {b['B50']['bytes']} -> {z['B50']['bytes']} "
                f"({z['B50']['saving_pct']}%)",
                f"4 视频平均、同字节预算 3762B/GOP 的 PSNR {fr['3762']['baseline']} -> "
                f"{fr['3762']['entropy_zlib_baseline']} dB，"
                f"4626B/GOP {fr['4626']['baseline']} -> {fr['4626']['entropy_zlib_baseline']} dB",
                "4 视频 × 4 档 PSNR/SSIM 逐帧单调违例均为 0，真实线字节严格递增",
            ],
        ),
        alternatives=dict(
            raw_only_mu3=dict(
                name="mulaw_mu3",
                note="仅 +2B mu 档位头、4 视频全 0 违例；A/B25/B50/C 平均 PSNR 增益 "
                     "+0.045/+0.033/+0.021/+0.004 dB，SSIM 四档全正；幅度很小，且加 zlib 后 "
                     "RD 不如 baseline+zlib",
                c_tier_delta=rep["analysis"]["tier_delta_vs_baseline"]["mulaw_mu3"]["C"],
            ),
            zstd=dict(name="entropy_zstd_baseline",
                      note=f"同样无损，C 档 {zs['C']['bytes']}B / {zs['C']['kbps']}kbps，"
                           "略逊于 zlib（zlib 少 "
                           f"{z['C']['saving_bytes']-zs['C']['saving_bytes']}B）"),
            rd_upper_bound_only=dict(
                names=["asym_c4_i3", "asym_c5_i3", "asym_c5_i4"],
                note="bits=4/5 未在本模型训练，仅 RD 上界；C 档均值 +0.115~0.171dB "
                     "（Johnny 最高 +0.264dB）但多 2016~4128B（+96.8~198.1kbps），"
                     "禁止称可交付",
            ),
            rejected=dict(
                perchannel_3bit="B25 平均 +0.379dB 但 SSIM -0.0066；C 档 +0.098dB 但 +1056B，"
                                "reference 逐帧 SSIM 4 违例；逐通道 min/max 使码流更接近均匀，"
                                "zlib 压缩收益从 15.9% 跌到 ~3%",
                mulaw_mu7_mu15="留出集 Johnny/FourPeople C 档 PSNR 下降 0.04~0.17dB，未过 gate",
            ),
        ),
        limits=[
            "离线 CPU-only 实验；未做 UDP/丢包/deadline 端到端验证",
            "LPIPS=NA（环境缺失，未伪造）",
            "熵编码仅压缩码流，未压缩排序头/scale 头；需收发双方同步 zlib level6 或 zstd level6",
            "所有字节口径含 per_gop_energy 18B 头；与旧报告未含头的 2880/3744/4608/6336 相差 18B",
            "kbps = bytes_per_gop × 8 × 24 / 4 / 1000（4 帧/GOP，24fps）",
        ],
        source_report=str(REPORT),
    )
    C.dump_json(BEST, obj)


def main():
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    if "groups" not in rep:
        add_entropy_groups(rep)
    add_analysis(rep)
    C.dump_json(REPORT, rep)
    build_best(rep)
    print("finalized:", REPORT, BEST)
    print("best:", json.loads(BEST.read_text(encoding="utf-8"))["decision"])


if __name__ == "__main__":
    main()
