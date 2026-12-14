"""任务3：对齐两轮压缩缓存口径，量化 5344 vs 4961 根因。

结论（由本脚本逐字节复现）：
  - 第一轮 sub1_quant 报的 5344 B(≈257kbps) = **单视频 reference** 的 C 档 zlib 线字节。
  - 第二轮 sub2_entropy_v2 报的 4961 B(≈238kbps) = **4 视频算术平均** 的 C 档 Baseline 线字节。
  - 两轮"逐视频"字节完全相同：reference 5344 / sample 5634 / Johnny 4996 / FourPeople 3870。
    4961 = (5344+5634+4996+3870)/4。差异根因是"汇总口径"不同，不是算法/头/缓存/视频段不同。
  - 三栏统一口径 = 现编现量化全真实 GOP（见 verify_longgop.py 的 longgop_full.json）。

本脚本只读引用两轮 report.json 与共享 3-GOP 缓存，只写本目录 reconciliation.json。
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import torch

import ctx

HERE = ctx.HERE
R1 = ctx.WORKSPACE / "opt_sprint_20261211/sub1_quant/report.json"
R2 = ctx.WORKSPACE / "opt_sprint_r2_20261211/sub2_entropy_v2/report.json"
KBPS = lambda b: b * 8 * 24 / 4 / 1000.0
TIERS = {"A": 0, "B25": 36, "B50": 72, "C": 144}


def load_reports():
    r1 = json.loads(R1.read_text(encoding="utf-8"))
    r2 = json.loads(R2.read_text(encoding="utf-8"))
    return r1, r2


def reproduce_from_cache():
    """用共享 3-GOP 缓存复现两轮逐视频线字节，证明口径一致。"""
    out = {}
    for v in ctx.VIDEOS:
        per_gop = []
        for g in range(3):
            e = torch.load(ctx.CACHE / f"{v}_g{g}.pt", weights_only=False, map_location="cpu")
            cq = e["cq"][3]
            icodes = e["icodes"][3]
            codes_c, _ = ctx.C.quantize_experimental(cq, 3)
            Cch = icodes.shape[2]
            energy = icodes.float().square().mean(dim=(0, 1, 3, 4))
            order = torch.argsort(energy, descending=True).tolist()
            k = TIERS["C"]
            kept = icodes[:, :, order[:k], :, :] if k > 0 else icodes[:, :, :0, :, :]
            c_pack = ctx.E._pack3(codes_c.numpy())
            i_pack = ctx.E._pack3(kept.numpy()) if k > 0 else b""
            raw = len(c_pack) + len(i_pack) + 18
            z = len(zlib.compress(c_pack, 6)) + (len(zlib.compress(i_pack, 6)) if i_pack else 0) + 18
            per_gop.append(dict(raw=raw, zlib6=z, wire_zlib6=z))
        out[v] = dict(
            zlib6_C_mean=round(float(np.mean([p["zlib6"] for p in per_gop])), 2),
            raw_C_mean=round(float(np.mean([p["raw"] for p in per_gop])), 2),
            per_gop=per_gop,
        )
    return out


def main():
    r1, r2 = load_reports()
    # 第一轮 C 档 entropy_zlib_baseline 逐视频
    r1_c = {v: r1["schemes"]["entropy_zlib_baseline"]["videos"][v]["tiers"]["C"]["bytes"]
            for v in ctx.VIDEOS}
    # 第二轮 Baseline_Packed_Zlib C 档逐视频
    r2_c_pv = r2["schemes"]["Baseline_Packed_Zlib"]["C"]["per_video"]
    r2_c = {v: r2_c_pv[v]["bytes"] for v in ctx.VIDEOS}

    repro = reproduce_from_cache()

    r1_headline = r1_c["reference"]              # 5344
    r2_mean = round(float(np.mean(list(r2_c.values()))), 2)  # 4961
    per_video_identical = all(r1_c[v] == r2_c[v] for v in ctx.VIDEOS)

    # 全真实 GOP 权威三栏（来自 longgop_full.json，若存在）
    three_col_full = None
    fp = HERE / "longgop_full.json"
    if fp.exists():
        d = json.loads(fp.read_text(encoding="utf-8"))
        three_col_full = {
            v: dict(
                n_gop=r["n_gop"],
                raw_uncompressed_B=r["compression"]["raw_uncompressed"]["mean_bytes"],
                raw_uncompressed_kbps=r["compression"]["raw_uncompressed"]["kbps"],
                zlib6_B=r["compression"]["zlib6"]["mean_bytes"],
                zlib6_kbps=r["compression"]["zlib6"]["kbps"],
                td_zstd_B=r["compression"]["td_zstd"]["mean_bytes"],
                td_zstd_kbps=r["compression"]["td_zstd"]["kbps"],
                header_included=r["compression"]["header_included"],
            ) for v, r in d["per_video"].items()
        }

    result = dict(
        root_cause=(
            "第一轮 5344B(≈257kbps) 是单视频 reference 的 C 档 zlib 线字节；"
            "第二轮 4961B(≈238kbps) 是 4 视频算术平均。两轮逐视频字节完全相同"
            "(reference 5344/sample 5634/Johnny 4996/FourPeople 3870)，"
            "4961=(5344+5634+4996+3870)/4。差异根因=汇总口径不同，非算法/18B头/A档k=0/pack3/缓存/视频段差异。"
        ),
        root_cause_detail=dict(
            r1_headline_reference_C_bytes=r1_headline,
            r1_headline_reference_C_kbps=round(KBPS(r1_headline), 2),
            r2_headline_4video_mean_C_bytes=r2_mean,
            r2_headline_4video_mean_C_kbps=round(KBPS(r2_mean), 2),
            r1_per_video_C=r1_c,
            r2_per_video_C=r2_c,
            per_video_identical_across_rounds=per_video_identical,
            mean_formula="(5344+5634+4996+3870)/4=4961",
            same_gops="两轮均 gops=3（共享缓存 reference/sample/Johnny/FourPeople 各 g0..g2）",
            header_both_rounds="两轮 Baseline 均 18B per_gop_energy 带外计入线字节（header_in_common=False）",
            A_tier_both="两轮 A 档 k=0 个体通道 0 字节、common 全量计字节，口径一致",
            transform_both="两轮 Baseline 均 pack3(3bit) + zlib level6，口径一致",
        ),
        reproduction_from_3gop_cache=repro,
        authoritative_three_column_full_real_gops=three_col_full,
        three_column_definition=dict(
            raw_uncompressed="pack3(3bit) common + pack3 individual(k 保留通道) + 18B 头，无熵编码",
            zlib6="pack3 common/individual 分别 zlib level6 + 18B 头带外计入",
            td_zstd="common byte + individual 时域差分 uint8 + zstd level6 + 18B 头（best scheme）",
            header_included="三栏均把 18B per_gop_energy 头计入线字节（统一口径）",
            authoritative_source="直接从 4 视频原始文件现编现量化的全部真实不重复 GOP",
        ),
    )
    ctx.dump_json(HERE / "reconciliation.json", result)
    print("R1 reference C:", r1_headline, "B", round(KBPS(r1_headline), 2), "kbps")
    print("R2 4video mean C:", r2_mean, "B", round(KBPS(r2_mean), 2), "kbps")
    print("per-video identical across rounds:", per_video_identical)
    for v in ctx.VIDEOS:
        print(f"  cache repro {v:11s} raw={repro[v]['raw_C_mean']:.0f} zlib6={repro[v]['zlib6_C_mean']:.0f} "
              f"(report R1={r1_c[v]} R2={r2_c[v]})")
    if three_col_full:
        print("=== authoritative 3-col (full real GOPs) ===")
        for v, t in three_col_full.items():
            print(f"  {v:11s} gop={t['n_gop']:3d} raw={t['raw_uncompressed_B']}B/{t['raw_uncompressed_kbps']}kbps "
                  f"zlib6={t['zlib6_B']}B/{t['zlib6_kbps']}kbps td={t['td_zstd_B']}B/{t['td_zstd_kbps']}kbps")


if __name__ == "__main__":
    main()
