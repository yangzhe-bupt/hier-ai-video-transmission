"""子Agent1：量化与熵编码优化（Model A 零重训）。

只写 opt_sprint_20261211/sub1_quant/；所有源目录只读。
口径：
- 4 独立视频 × 3 GOP × 4 档 A/B25/B50/C (k=0/36/72/144)
- per_gop_energy 排序：18B 位图头计入真实线字节
- 缺失 individual 通道反量化填中性 0.0
- kbps@24fps = bytes_per_gop * 8 * 24 / 4 / 1000

用法：
  python quant_exp.py --smoke     # 1 GOP 基线校验
  python quant_exp.py             # 全量
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"E:/PING_6G_AI_Codec_20261209/overnight_iter_20261210/scripts")
import common as C  # noqa: E402

import zstandard as zstd  # noqa: E402

N_GOP = 3
KS = {"A": 0, "B25": 36, "B50": 72, "C": 144}
TIERS = list(KS)
CACHE = HERE / "feature_cache.pt"
PROGRESS = HERE / "progress.jsonl"
REPORT = HERE / "report.json"
BEST = HERE / "best_quant.json"
T0 = time.time()
TIME_LIMIT_S = 45 * 60


def log(msg: str):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)


def check_time():
    if time.time() - T0 > TIME_LIMIT_S:
        raise TimeoutError("elapsed > 45min; partial results already flushed")


# ------------------------- 特征缓存 -------------------------
def build_features(videos, n_gop):
    if CACHE.exists():
        data = torch.load(CACHE, weights_only=False)
        if all(v in data and len(data[v]) >= n_gop for v in videos):
            log(f"feature cache loaded: {CACHE}")
            return data
    model = C.build_model()
    data = {}
    with torch.inference_mode():
        for v in videos:
            entries = []
            for g, (gop, actual) in enumerate(C.iter_gops(v, n_gop)):
                common_raw, individual_raw = C.codec.encode(model, gop)
                entries.append(dict(gop=gop, actual=actual,
                                    common=common_raw.detach().clone(),
                                    individual=individual_raw.detach().clone()))
                if g == 0:
                    c = common_raw.detach()
                    i = individual_raw.detach()
                    log(f"  {v} common[{tuple(c.shape)}] min={c.min():.3f} max={c.max():.3f} "
                        f"individual[{tuple(i.shape)}] min={i.min():.3f} max={i.max():.3f}")
            data[v] = entries
            log(f"encoded features for {v}: {len(entries)} GOPs")
    torch.save(data, CACHE)
    return data


# ------------------------- 量化器 -------------------------
def q_global(x: torch.Tensor, bits: int):
    level = (1 << bits) - 1
    step = 2.0 / level
    codes = torch.round((x.clamp(-1, 1) + 1) / step).to(torch.uint8)
    deq = -1.0 + codes.float() * step
    return deq, codes, 0


def q_perchannel(x: torch.Tensor, bits: int):
    """逐通道 min/max 量化；header = C 通道 × (float16 min + float16 max) = 4C B。"""
    level = (1 << bits) - 1
    dims = (0, 1, 3, 4)
    mn = x.amin(dim=dims, keepdim=True)
    mx = x.amax(dim=dims, keepdim=True)
    rng = (mx - mn).clamp_min(1e-8)
    codes = torch.round(((x - mn) / rng).clamp(0, 1) * level).to(torch.uint8)
    deq = mn + codes.float() * (rng / level)
    ch = x.shape[2]
    return deq, codes, 4 * ch


def mulaw_compand(x, mu):
    y = torch.log1p(mu * x.abs()) / math.log1p(mu)
    return torch.where(x >= 0, y, -y)


def mulaw_expand(y, mu):
    x = torch.expm1(y.abs() * math.log1p(mu)) / mu
    return torch.where(y >= 0, x, -x)


def q_mulaw(x: torch.Tensor, bits: int, mu: int):
    y = mulaw_compand(x.clamp(-1, 1), mu)
    deq_y, codes, _ = q_global(y, bits)
    return mulaw_expand(deq_y, mu), codes, 1  # 1B 存 mu 档位


SCHEMES = {
    "baseline": dict(kind="global", bits_c=3, bits_i=3, mu=None),
    "perchannel_3bit": dict(kind="perchan", bits_c=3, bits_i=3, mu=None),
    "mulaw_mu3": dict(kind="mulaw", bits_c=3, bits_i=3, mu=3),
    "mulaw_mu7": dict(kind="mulaw", bits_c=3, bits_i=3, mu=7),
    "mulaw_mu15": dict(kind="mulaw", bits_c=3, bits_i=3, mu=15),
    "asym_c4_i3": dict(kind="perchan", bits_c=4, bits_i=3, mu=None),
    "asym_c5_i3": dict(kind="perchan", bits_c=5, bits_i=3, mu=None),
    "asym_c5_i4": dict(kind="perchan", bits_c=5, bits_i=4, mu=None),
}


def quant_one(x, cfg, branch):
    bits = cfg["bits_c"] if branch == "common" else cfg["bits_i"]
    if cfg["kind"] == "global":
        return q_global(x, bits)
    if cfg["kind"] == "perchan":
        return q_perchannel(x, bits)
    if cfg["kind"] == "mulaw":
        return q_mulaw(x, bits, cfg["mu"])
    raise ValueError(cfg["kind"])


def build_branch_custom(deq: torch.Tensor, order, k: int) -> torch.Tensor:
    """按 order 保留前 k 个通道的反量化值；缺失通道填中性 0.0（非量化码 0）。"""
    branch = torch.zeros_like(deq, dtype=torch.float32)
    if k <= 0:
        return branch
    ch = torch.as_tensor(list(order)[:k], dtype=torch.long)
    branch[:, :, ch, :, :] = deq[:, :, ch, :, :]
    return branch


def entropy_bytes(codes, bits, order_header=0, scale_header=0, mode_header=0):
    raw_bytes = C.pack(codes.cpu().numpy(), bits)
    raw = len(raw_bytes)
    comp = zlib.compress(raw_bytes, 6)
    zstd_comp = zstd.ZstdCompressor(level=6).compress(raw_bytes)
    return dict(raw=raw, zlib_len=len(comp), zstd_len=len(zstd_comp),
                total_raw=raw + order_header + scale_header + mode_header,
                total_zlib=len(comp) + order_header + scale_header + mode_header,
                total_zstd=len(zstd_comp) + order_header + scale_header + mode_header)


# ------------------------- 评测 -------------------------
def evaluate_scheme(model, features, videos, n_gop, cfg, schemes_to_run=None):
    out = {}
    for v in videos:
        cells = {t: [] for t in TIERS}
        for g in range(n_gop):
            f = features[v][g]
            gop, actual = f["gop"], f["actual"]
            cq, cc, ch_hdr = quant_one(f["common"], cfg, "common")
            iq, ic, i_hdr_all = quant_one(f["individual"], cfg, "individual")
            # per_gop_energy：individual 码域 L2 能量降序（18B 位图头）
            energy = ic.float().square().mean(dim=(0, 1, 3, 4))
            order = torch.argsort(energy, descending=True).tolist()
            order_hdr = math.ceil(len(order) / 8)
            for tier in TIERS:
                k = min(KS[tier], len(order))
                kept = order[:k]
                branch = build_branch_custom(iq, order, k)
                frames = C.decode_to_frames(model, cq, branch, actual)
                ps = [C.psnr(frames[t], gop[0, t]) for t in range(actual)]
                ss = [C.ssim(frames[t], gop[0, t]) for t in range(actual)]
                codes_kept = ic[:, :, kept, :, :] if k > 0 else ic[:, :, :0, :, :]
                mode_hdr = 1 if cfg["kind"] == "mulaw" else 0
                scale_common = ch_hdr
                scale_ind = 4 * k if cfg["kind"] == "perchan" else 0
                base_hdr = order_hdr + mode_hdr
                b_common = C.pack_bytes(cc, cfg["bits_c"])
                b_ind = C.pack_bytes(codes_kept, cfg["bits_i"]) if k > 0 else 0
                e_common = entropy_bytes(cc, cfg["bits_c"],
                                         order_header=0, scale_header=scale_common,
                                         mode_header=mode_hdr)
                e_ind = entropy_bytes(codes_kept, cfg["bits_i"],
                                      order_header=0, scale_header=scale_ind,
                                      mode_header=0) if k > 0 else dict(
                                          raw=0, zlib_len=0, zstd_len=0,
                                          total_raw=0, total_zlib=0, total_zstd=0)
                cells[tier].append(dict(
                    psnr=ps, ssim=ss, actual=actual,
                    bytes_common=b_common, bytes_ind=b_ind,
                    header=base_hdr, scale_common=scale_common, scale_ind=scale_ind,
                    total=b_common + b_ind + base_hdr + scale_common + scale_ind,
                    ent_common=e_common, ent_ind=e_ind,
                ))
        summary = {}
        for tier in TIERS:
            cs = cells[tier]
            ps = [x for c in cs for x in c["psnr"]]
            ss = [x for c in cs for x in c["ssim"]]
            tot = int(round(float(np.mean([c["total"] for c in cs]))))
            e_zlib = int(round(float(np.mean([c["ent_common"]["total_zlib"] +
                                              c["ent_ind"]["total_zlib"] +
                                              c["header"] for c in cs]))))
            e_zstd = int(round(float(np.mean([c["ent_common"]["total_zstd"] +
                                              c["ent_ind"]["total_zstd"] +
                                              c["header"] for c in cs]))))
            summary[tier] = dict(
                psnr=round(float(np.mean(ps)), 4),
                ssim=round(float(np.mean(ss)), 5),
                bytes=tot,
                bytes_breakdown=dict(
                    common=int(round(float(np.mean([c["bytes_common"] for c in cs])))),
                    individual=int(round(float(np.mean([c["bytes_ind"] for c in cs])))),
                    order_header=int(round(float(np.mean([c["header"] for c in cs])))),
                    scale_common=int(round(float(np.mean([c["scale_common"] for c in cs])))),
                    scale_ind=int(round(float(np.mean([c["scale_ind"] for c in cs])))),
                ),
                kbps=round(tot * 8 * 24 / 4 / 1000, 2),
                entropy_zlib=dict(bytes=e_zlib, kbps=round(e_zlib * 0.048, 2)),
                entropy_zstd=dict(bytes=e_zstd, kbps=round(e_zstd * 0.048, 2)),
            )
        mono = {}
        for metric in ("psnr", "ssim"):
            n_frames = min(c["actual"] for t in TIERS for c in cells[t])
            viol = 0
            comps = 0
            for fi in range(n_frames):
                seq = [float(np.mean([c[metric][fi] for c in cells[t]])) for t in TIERS]
                for a in range(len(TIERS) - 1):
                    comps += 1
                    if seq[a] > seq[a + 1] + (1e-6 if metric == "psnr" else 1e-9):
                        viol += 1
            mono[metric] = dict(violations=viol, comparisons=comps)
        out[v] = dict(tiers=summary, frame_monotonic=mono)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--schemes", default="")
    args = ap.parse_args()

    torch.set_num_threads(4)
    videos = ("reference",) if args.smoke else tuple(C.VIDEOS)
    n_gop = 1 if args.smoke else N_GOP
    feats = build_features(videos, n_gop)
    model = C.build_model()

    if args.smoke:
        with torch.inference_mode():
            r = evaluate_scheme(model, feats, videos, n_gop, SCHEMES["baseline"])
        t = r["reference"]["tiers"]
        print(json.dumps(t, ensure_ascii=False, indent=2))
        print("SMOKE reference A/C:", t["A"]["psnr"], t["C"]["psnr"])
        return

    names = [s for s in SCHEMES if not args.schemes or s in args.schemes.split(",")]
    report = dict(
        evidence_kind="sub1_quant_entropy",
        status="OFFLINE_ONLY",
        model="PING_LAN_TRAINED_20261201_moe_3bit",
        checkpoint_sha256=C.EXPECTED_CKPT_SHA,
        videos=list(C.VIDEOS),
        video_roles={v: ("train" if v in C.TRAINSET else "holdout") for v in C.VIDEOS},
        gops=N_GOP,
        order="per_gop_energy",
        order_header_bytes=18,
        tiers=KS,
        kbps_formula="bytes_per_gop * 8 * 24 / 4 / 1000",
        notes=[
            "真实线字节含 per_gop_energy 18B 位图头与逐通道 min/max float16 scale 头",
            "个体通道缺失填中性 0.0，不是量化码 0",
            "LPIPS=NA（环境无该库），未伪造",
            "bits=4/5 未在该模型训练，仅作 RD 上界参考，禁止称可交付",
            "zlib level 6 / zstandard level 6 对打包码流无损压缩，画质不变",
        ],
        schemes={},
        elapsed_s=0,
    )
    with torch.inference_mode():
        for name in names:
            log(f"start scheme {name}")
            result = evaluate_scheme(model, feats, videos, n_gop, SCHEMES[name])
            report["schemes"][name] = result
            report["elapsed_s"] = round(time.time() - T0, 1)
            C.dump_json(REPORT, report)
            with open(PROGRESS, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(scheme=name, elapsed_s=report["elapsed_s"]),
                                   ensure_ascii=False) + "\n")
            log(f"done scheme {name}: " + " ".join(
                f"{v}:C={result[v]['tiers']['C']['psnr']:.3f}dB/{result[v]['tiers']['C']['bytes']}B"
                for v in videos))
            check_time()
    report["elapsed_s"] = round(time.time() - T0, 1)
    C.dump_json(REPORT, report)
    log("report written: " + str(REPORT))


if __name__ == "__main__":
    main()
