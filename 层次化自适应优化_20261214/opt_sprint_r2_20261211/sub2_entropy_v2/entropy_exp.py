"""阶段A 子Agent2：5 类完全可逆预处理+熵编码组合，4 视频×4 档全测。

铁律：
- 每个方案解压后量化码与原码 100% 逐位一致（assert），bit_exact 写入报告。
- 记录单 GOP 压缩+解压耗时（ms），筛选门槛 < 3ms。
- 4 视频固定，禁用 check.mp4；LPIPS=NA；bits=4/5 未训不可交付。
- 所有产物只写 sub2_entropy_v2/。

用法：
  python entropy_exp.py --smoke   # 1 GOP reference，烟雾测试（含逐位校验）
  python entropy_exp.py            # 全量：4 视频×3 GOP×4 档×全部方案
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, r"E:/PING_6G_AI_Codec_20261209/overnight_iter_20261210/scripts")
import common as C  # noqa: E402
import best_entropy_v2 as E  # noqa: E402

CACHE = Path(r"E:/PING_6G_AI_Codec_20261209/opt_sprint_20261211/sub1_quant/feature_cache.pt")
REPORT = HERE / "report.json"
PROGRESS = HERE / "progress.jsonl"
KS = {"A": 0, "B25": 36, "B50": 72, "C": 144}
TIERS = list(KS)
N_GOP = 3
T0 = time.time()
TIME_LIMIT_S = 45 * 60


def log(msg: str):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def load_cache():
    if not CACHE.exists():
        raise FileNotFoundError(CACHE)
    return torch.load(CACHE, weights_only=False)


def make_codes(entry, k):
    """返回 (cc_codes, ci_kept_codes, header_bytes, order)。全部为 uint8 codes 0..7。"""
    cc, _ = C.quantize_experimental(entry["common"], 3)     # (1,1,120,8,8)
    ic, _ = C.quantize_experimental(entry["individual"], 3)  # (1,4,144,4,4)
    energy = ic.float().square().mean(dim=(0, 1, 3, 4))
    order = torch.argsort(energy, descending=True).tolist()  # 144 通道能量降序
    kept = order[:k]
    cck = cc.cpu().numpy().astype(np.uint8)
    cik = (ic[:, :, kept, :, :].cpu().numpy().astype(np.uint8)
           if k > 0 else np.zeros((1, 4, 0, 4, 4), dtype=np.uint8))
    # 18B per_gop_energy 位图头：bit=1 表示该通道保留
    hb = bytearray(18)
    for ch in kept:
        hb[ch // 8] |= (1 << (ch % 8))
    return cck, cik, bytes(hb), order


def measure(scheme, cck, cik, hb, reps):
    """返回 (wire_cost, bit_exact, ms_per_gop)。压缩+解压耗时取 reps 次均值。"""
    wire, cs, ix = E.compress_codes(cck, cik, hb, scheme)
    rc, ri, rh = E.decompress_codes(cs, ix, cck.shape, cik.shape, scheme)
    exact = np.array_equal(cck, rc) and np.array_equal(cik, ri)
    if not exact:
        raise AssertionError(f"bit-exact FAIL for {scheme}")
    if not E.SCHEMES[scheme]["header_in_common"] and rh is not None:
        raise AssertionError("header should be carried out-of-band")
    if E.SCHEMES[scheme]["header_in_common"] and rh != hb:
        raise AssertionError(f"header roundtrip FAIL for {scheme}")
    t0 = time.perf_counter()
    for _ in range(reps):
        _, cs2, ix2 = E.compress_codes(cck, cik, hb, scheme)
        E.decompress_codes(cs2, ix2, cck.shape, cik.shape, scheme)
    ms = (time.perf_counter() - t0) / reps * 1000.0
    return wire, exact, ms


def run(videos, n_gop, schemes):
    feats = load_cache()
    reps_map = {"lzma": 2, "zstd": 6, "zlib": 10}
    results = {}
    for v in videos:
        results[v] = {}
        for g in range(n_gop):
            entry = feats[v][g]
            cells = {}
            for tier in TIERS:
                k = KS[tier]
                cck, cik, hb, order = make_codes(entry, k)
                cells[tier] = dict(cck=cck, cik=cik, hb=hb, order=order)
            for sname in schemes:
                codec = E.SCHEMES[sname]["codec"][0]
                reps = reps_map[codec]
                for tier in TIERS:
                    c = cells[tier]
                    wire, exact, ms = measure(sname, c["cck"], c["cik"], c["hb"], reps)
                    key = f"{sname}||{tier}"
                    results[v].setdefault(key, []).append(dict(
                        wire=wire, bit_exact=exact, ms=ms))
            log(f"  {v} g{g} done ({len(schemes)} schemes x {len(TIERS)} tiers)")
    return results


def aggregate(results, videos, n_gop, schemes):
    agg = {}
    for sname in schemes:
        agg[sname] = {}
        for tier in TIERS:
            wires, mss, exacts = [], [], []
            per_video = {}
            for v in videos:
                vw, vm, ve = [], [], []
                for cell in results[v][f"{sname}||{tier}"]:
                    vw.append(cell["wire"]); vm.append(cell["ms"]); ve.append(cell["bit_exact"])
                b = int(round(float(np.mean(vw))))
                per_video[v] = dict(
                    bytes=b, kbps=round(b * 8 * 24 / 4 / 1000, 2),
                    ms=round(float(np.mean(vm)), 4),
                    bit_exact=all(ve))
                wires.extend(vw); mss.extend(vm); exacts.extend(ve)
            b = int(round(float(np.mean(wires))))
            agg[sname][tier] = dict(
                bytes=b, kbps=round(b * 8 * 24 / 4 / 1000, 2),
                compress_decompress_ms=round(float(np.mean(mss)), 4),
                bit_exact=all(exacts),
                per_video=per_video)
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(4)

    if args.smoke:
        videos = ("reference",)
        n_gop = 1
        schemes = list(E.SCHEMES)
        log("SMOKE: 1 GOP reference, all schemes")
    else:
        videos = tuple(C.VIDEOS)
        n_gop = N_GOP
        schemes = list(E.SCHEMES)
        log(f"FULL: {len(videos)} videos x {n_gop} GOP x {len(TIERS)} tiers x {len(schemes)} schemes")

    raw = run(videos, n_gop, schemes)
    agg = aggregate(raw, videos, n_gop, schemes)

    base = agg["Baseline_Packed_Zlib"]
    gate = 3.0
    # 逐方案：是否全 bit_exact、是否过 <3ms 门槛、相对基线字节节省
    for s in agg:
        exact_all = all(agg[s][t]["bit_exact"] for t in TIERS)
        ms_max = max(agg[s][t]["compress_decompress_ms"] for t in TIERS)
        agg[s]["_summary"] = dict(
            bit_exact_all=exact_all,
            max_ms_across_tiers=ms_max,
            gate_pass=bool(exact_all and ms_max < gate),
            savings_vs_baseline_bytes={t: base[t]["bytes"] - agg[s][t]["bytes"] for t in TIERS},
            savings_vs_baseline_pct={t: round((base[t]["bytes"] - agg[s][t]["bytes"]) /
                                              base[t]["bytes"] * 100, 2) for t in TIERS},
        )

    # 选最优：先过门槛，再按 C 档字节最小；C 相同比平均
    cands = [(s, agg[s]["C"]["bytes"], float(np.mean([agg[s][t]["bytes"] for t in TIERS])))
             for s in agg if agg[s]["_summary"]["gate_pass"]]
    cands.sort(key=lambda x: (x[1], x[2]))
    best = cands[0][0] if cands else None

    report = dict(
        evidence_kind="sub2_entropy_v2_lossless_entropy",
        status="OFFLINE_ONLY",
        goal="零画质损失的码率优化（非画质提升）",
        model="PING_LAN_TRAINED_20261201_moe_3bit",
        checkpoint_sha256=C.EXPECTED_CKPT_SHA,
        feature_cache=str(CACHE),
        videos=list(videos),
        video_roles={v: ("train_tune" if v in C.TRAINSET else "holdout") for v in videos},
        forbidden_video="check.mp4 (与 reference_original.mp4 同 SHA256，已剔除)",
        gops=n_gop,
        bits=3,
        tiers=KS,
        kbps_formula="bytes_per_gop * 8 * 24 / 4 / 1000 (4 帧/GOP, 24fps)",
        header="18B per_gop_energy 位图头；方案1-4 带外直传，方案5 并入压缩流",
        gate=dict(bit_exact_required=True, compress_decompress_ms_lt=gate),
        timing_note="每 GOP 压缩+解压耗时为 reps 次均值：zlib=10/zstd=6/lzma=2；CPU 并发阶段，绝对值仅供相对比较",
        lpips="NA (环境缺失，未伪造)",
        notes=[
            "所有方案对 3bit 量化码做双射变换+无损压缩，解压逐位一致，0.0000 dB 画质损失",
            "缺失通道按约定 order 截断，反量化填中性 0.0（非量化码 0）",
            "bits=4/5 未在本模型训练，本实验不涉及，不可交付",
            "TemporalDelta: delta[0]=c[0], delta[t]=(c[t]-c[t-1])%8；CF 布局(1,k,4,4,4) 通道优先转置",
            "SpatialDelta: common 每行 8x8 内相邻像素 mod8 差分",
        ],
        wrapper_api=dict(
            compress="compress_gop(codes_common, codes_ind, header_bytes, order, scheme=DEFAULT_SCHEME) -> bytes",
            decompress="decompress_gop(blob) -> (codes_common, codes_ind, header_bytes, order)",
            default_scheme=E.DEFAULT_SCHEME,
            recommended_scheme=best,
        ),
        schemes=agg,
        best_scheme=best,
        best_pass_gate=bool(best is not None),
        elapsed_s=round(time.time() - T0, 1),
    )
    C.dump_json(REPORT, report)
    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(mode="smoke" if args.smoke else "full",
                                best=best, elapsed_s=report["elapsed_s"]), ensure_ascii=False) + "\n")

    log(f"best_scheme={best}  report={REPORT}")
    if best:
        log(f"best C={agg[best]['C']['bytes']}B/{agg[best]['C']['kbps']}kbps "
            f"ms={agg[best]['C']['compress_decompress_ms']} "
            f"save_vs_base={agg[best]['_summary']['savings_vs_baseline_bytes']['C']}B")
    # 打印速览
    for s in agg:
        sm = agg[s]["_summary"]
        log(f"  {s:28s} C={agg[s]['C']['bytes']:5d}B ms={agg[s]['C']['compress_decompress_ms']:7.3f} "
            f"exact={sm['bit_exact_all']} gate={sm['gate_pass']}")


if __name__ == "__main__":
    main()
