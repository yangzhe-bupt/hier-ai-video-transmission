"""任务2+3：真实不重复长 GOP 复验 + 压缩口径统一。

任务2：
  - 4 独立视频全部真实 GOP（count 足够大，不循环拼接；y4m W/H 用 tag2val 解析）。
  - ① per_gop_energy 4 档 A/B25/B50/C = k{0,36,72,144} 逐帧 PSNR/SSIM 单调性（能量降序，
       缺失通道填中性 0.0），逐视频逐档报告违例数。
  - ② TemporalDelta_U8_Zstd 无损压缩 bit_exact + 真实平均码率 ~220kbps，逐视频字节口径。
任务3：
  - 同一批真实 GOP 上给出 原始未压缩(pack3) / zlib6 / TemporalDelta_U8_Zstd 三栏对照，
       明确字节、kbps、18B 头是否计入；并量化两轮 5344 vs 4961 根因。

用法：
  python verify_longgop.py --smoke    # 10秒级烟雾测试：每视频少量 GOP
  python verify_longgop.py            # 全量真实 GOP
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

import ctx

HERE = ctx.HERE
BITS = 3
TIER_KS = {"A": 0, "B25": 36, "B50": 72, "C": 144}
KBPS = lambda b: b * 8 * 24 / 4 / 1000.0  # 4 帧/GOP, 24fps（与两轮报告同公式）
SCHEME = ctx.E.DEFAULT_SCHEME  # TemporalDelta_U8_Zstd


def channel_energy(icodes):
    return icodes.float().square().mean(dim=(0, 1, 3, 4))


def monotonic_violations(gop_cells, ks, metric, tol):
    """两种口径的单调性（k 增大时 PSNR/SSIM 非降）：
    - strict  : 逐(GOP,帧)对齐检查（更严格，本轮新增）。
    - phase1  : 先按帧号跨 GOP 求均值，再检查（phase1_layering.frame_monotonic 原口径，历史"0违例"来源）。
    """
    def check(seq_list):
        viol = comps = 0
        details = []
        for seq in seq_list:
            for i, (a, b) in enumerate(zip(seq, seq[1:])):
                comps += 1
                if a > b + tol:
                    viol += 1
                    details.append(dict(tier_pair=f"{ks[i]}>{ks[i+1]}", delta=round(a - b, 12)))
        return dict(violations=viol, comparisons=comps,
                    max_delta=round(max([d["delta"] for d in details], default=0.0), 12),
                    details=details[:20])

    # 末 GOP 可能不足 4 帧（actual<4），按每个 GOP 自身的真实帧数处理。
    n_frames = max(len(cell[ks[0]][metric]) for cell in gop_cells)
    strict_seqs = []
    for gi, cell in enumerate(gop_cells):
        nf = len(cell[ks[0]][metric])
        for t in range(nf):
            strict_seqs.append([cell[k][metric][t] for k in ks])
    strict = check(strict_seqs)

    phase1_seqs = []
    for t in range(n_frames):
        # 只对该帧号真实存在的 GOP 求均值（末 GOP 缺帧不参与该帧号）。
        present = [cell for cell in gop_cells if len(cell[ks[0]][metric]) > t]
        if not present:
            continue
        phase1_seqs.append([float(np.mean([cell[k][metric][t] for cell in present])) for k in ks])
    phase1 = check(phase1_seqs)
    return dict(strict=strict, phase1_mean_first=phase1)


def process_video(model, vname, max_gop):
    t0 = time.perf_counter()
    gop_iter = ctx.C.iter_gops(vname, max_gop)
    raw_gops, actuals = [], []
    with torch.inference_mode():
        for gop, actual in gop_iter:
            raw_gops.append(gop)
            actuals.append(actual)
    n_gop = len(raw_gops)
    real_frames = sum(actuals)
    # 不重复声明：GOP 之间逐帧不重复（iter_gops 顺序读，无 loop 拼接）。
    # 用首帧感知哈希粗校验相邻 GOP 是否重复。
    dup_pairs = 0
    prev = None
    for g in raw_gops:
        sig = hash(g[0, 0].numpy().tobytes())
        if prev is not None and sig == prev:
            dup_pairs += 1
        prev = sig

    gop_cells = []           # 逐 GOP -> {tier: {psnr:[], ssim:[]}}
    # 三栏 + 压缩逐 GOP 记录（C 档 k=144）
    raw_uncompressed = []    # pack3 common + pack3 individual + 18B 头
    zlib6_bytes = []
    td_zstd_bytes = []
    bit_exact_flags = []
    per_gop_byte_detail = []

    with torch.inference_mode():
        for gi, (gop, actual) in enumerate(zip(raw_gops, actuals)):
            common, individual = ctx.codec.encode(model, gop)
            # 量化到 3bit 码域（全保真：量化是 codec 固有，不是本节引入）
            codes_c, cq = ctx.C.quantize_experimental(common, BITS)
            icodes, _ = ctx.C.quantize_experimental(individual, BITS)
            # per_gop_energy 通道能量降序
            order = torch.argsort(channel_energy(icodes), descending=True).tolist()
            header = bytes((gi % 256,)) * 18  # 18B 位图头（占位；口径=带外直传，计入线字节）

            cell = {}
            for tier, k in TIER_KS.items():
                branch = ctx.C.build_branch(icodes, order, k, BITS)
                out = ctx.C.decode_to_frames(model, cq, branch, actual)
                ps = [ctx.C.psnr(out[t], gop[0, t]) for t in range(actual)]
                ss = [ctx.C.ssim(out[t], gop[0, t]) for t in range(actual)]
                cell[tier] = dict(psnr=ps, ssim=ss)
            gop_cells.append(cell)

            # ---- 压缩口径（C 档，全 144 通道按能量降序重排）----
            ci_c = icodes[:, :, order, :, :]  # (1,4,144,4,4)
            cc_np = codes_c.numpy()
            ci_np = ci_c.numpy()
            # 原始未压缩(pack3)：common pack3 + individual pack3 + 18B 头
            c_pack = ctx.E._pack3(cc_np)
            i_pack = ctx.E._pack3(ci_np)
            raw_bytes = len(c_pack) + len(i_pack) + 18
            # zlib6（Baseline_Packed_Zlib 口径：pack3 + zlib level6，18B 头带外计入）
            import zlib
            z_bytes = len(zlib.compress(c_pack, 6)) + len(zlib.compress(i_pack, 6)) + 18
            # TemporalDelta_U8_Zstd（best scheme）
            wire, cs, ix = ctx.E.compress_codes(cc_np, ci_np, header, SCHEME)
            rc, ri, _ = ctx.E.decompress_codes(cs, ix, cc_np.shape, ci_np.shape, SCHEME)
            exact = bool(np.array_equal(rc, cc_np) and np.array_equal(ri, ci_np))
            raw_uncompressed.append(raw_bytes)
            zlib6_bytes.append(z_bytes)
            td_zstd_bytes.append(wire)
            bit_exact_flags.append(exact)
            per_gop_byte_detail.append(dict(gop=gi, actual=actual,
                raw=raw_bytes, zlib6=z_bytes, td_zstd=wire, bit_exact=exact))

    ks = list(TIER_KS.keys())
    mono = {}
    for metric, tol in (("psnr", 1e-6), ("ssim", 1e-9)):
        mono[metric] = monotonic_violations(gop_cells, ks, metric, tol)

    # 逐档均值（跨 GOP、跨帧）
    tier_means = {}
    for tier in ks:
        tier_means[tier] = dict(
            psnr=float(np.mean([m[tier]["psnr"][t] for m in gop_cells for t in range(len(m[tier]["psnr"]))])),
            ssim=float(np.mean([m[tier]["ssim"][t] for m in gop_cells for t in range(len(m[tier]["ssim"]))])),
        )

    def agg(arr):
        s = sum(arr)
        return dict(total_bytes=s, mean_bytes=round(s / len(arr), 2), kbps=round(KBPS(s / len(arr)), 2))

    res = dict(
        n_gop=n_gop, real_frames=real_frames, duplicate_adjacent_gop_pairs=dup_pairs,
        nonrepeat_declaration=("顺序读取真实帧，无循环拼接；相邻 GOP 首帧重复对数=%d" % dup_pairs),
        monotonic=mono, tier_means=tier_means,
        compression=dict(
            scheme=SCHEME, bit_exact_all=all(bit_exact_flags),
            raw_uncompressed=agg(raw_uncompressed),
            zlib6=agg(zlib6_bytes),
            td_zstd=agg(td_zstd_bytes),
            header_included=True,  # 三栏均把 18B 头计入线字节
        ),
        per_gop_byte_detail=per_gop_byte_detail,
        elapsed_s=round(time.perf_counter() - t0, 2),
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.perf_counter()
    max_gop = 2 if args.smoke else 100000
    tag = "smoke" if args.smoke else "full"
    model = ctx.C.build_model()
    out = {}
    for v in ctx.VIDEOS:
        r = process_video(model, v, max_gop)
        out[v] = r
        ps = r["monotonic"]["psnr"]; ss = r["monotonic"]["ssim"]
        print(f"[{tag}] {v:11s} gop={r['n_gop']:3d} frames={r['real_frames']:3d} "
              f"psnr_viol(strict/phase1)={ps['strict']['violations']}/{ps['phase1_mean_first']['violations']} "
              f"ssim_viol(strict/phase1)={ss['strict']['violations']}/{ss['phase1_mean_first']['violations']} "
              f"bit_exact={r['compression']['bit_exact_all']} "
              f"td_kbps={r['compression']['td_zstd']['kbps']} "
              f"({r['elapsed_s']}s)", flush=True)
    summary = dict(
        mode=tag, max_gop_per_video=max_gop,
        total_gop=sum(r["n_gop"] for r in out.values()),
        total_real_frames=sum(r["real_frames"] for r in out.values()),
        all_nonrepeat=all(r["duplicate_adjacent_gop_pairs"] == 0 for r in out.values()),
        all_bit_exact=all(r["compression"]["bit_exact_all"] for r in out.values()),
        total_psnr_violations_strict=sum(r["monotonic"]["psnr"]["strict"]["violations"] for r in out.values()),
        total_ssim_violations_strict=sum(r["monotonic"]["ssim"]["strict"]["violations"] for r in out.values()),
        total_psnr_violations_phase1=sum(r["monotonic"]["psnr"]["phase1_mean_first"]["violations"] for r in out.values()),
        total_ssim_violations_phase1=sum(r["monotonic"]["ssim"]["phase1_mean_first"]["violations"] for r in out.values()),
        elapsed_s=round(time.perf_counter() - t0, 2),
    )
    ctx.dump_json(HERE / f"longgop_{tag}.json", dict(summary=summary, per_video=out))
    print(f"[{tag}] DONE summary={summary}", flush=True)


if __name__ == "__main__":
    main()
