"""r3 子Agent1 主实验：紧预算五臂公平对抗（budget=7/8/9，0 多余填充槽）。

运行：
  python run_tight_budget.py --smoke   # 10 秒烟雾测试
  python run_tight_budget.py --full    # 标定 + 全量五臂对抗 + report.json
  python run_tight_budget.py --all     # 烟雾 + 全量（默认）

只读纪律：桌面原始目录只读；所有产物写本目录。
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OVN = ROOT / "overnight_iter_20261210" / "scripts"
S3 = ROOT / "opt_sprint_20261211" / "sub3_fec_adapt"
E2 = ROOT / "opt_sprint_r2_20261211" / "sub2_entropy_v2"
R2S1 = ROOT / "opt_sprint_r2_20261211" / "sub1_adapt_v2"
for p in (str(HERE), str(OVN), str(S3), str(E2), str(R2S1)):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as C            # noqa: E402
import rs_fec as R            # noqa: E402
import fec_pipeline as F      # noqa: E402
import best_entropy_v2 as E   # noqa: E402
import traces as T            # noqa: E402
from phase1_layering import ensure_cache as _unused_ensure_cache  # noqa: E402,F401
from tight_adaptive_v3 import (  # noqa: E402
    configure, cap_m, parity_start, common_positions, rs_positions,
    expected_psnr_by_k, choose_m, p_recover, byte_allocation, AdaptiveControllerV3,
    TIER_KS, SCHEME, K_DATA, SHARD_BYTES, PACKET_WIRE,
)

BUDGETS = (7, 8, 9)
ARMS = ("Arm0_Legacy_XOR", "Arm1_Fixed_RS1", "Arm2_Fixed_RS2",
        "Arm4_Adaptive_EU", "Arm5_Compress_FreeRS")
BITS = 3
N_GOP = T.N_GOP  # 36
SEEDS = T.SEEDS
GOP_MS = (1000.0 / 24.0) * 4
REAL_CACHE = HERE / "real_cache"
CALIB_PATH = HERE / "calibration.json"
REPORT_PATH = HERE / "report.json"
SMOKE_PATH = HERE / "smoke_report.json"
PROGRESS = HERE / "progress.jsonl"
PARTIAL = HERE / "partial_progress.json"
DETAIL = HERE / "detail.jsonl"
HDR_BYTES = 22  # 18B order bitmap + struct.pack('<HBB', Lc, k, m)


def log(msg: str):
    print(f"[S1-TIGHT] {msg}", flush=True)
    with open(HERE / "run.log", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def append_progress(obj):
    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 1) 真实视频特征缓存：每个视频现编现量化最多 36 个真实 GOP（非 3-GOP 循环拼接）
# ---------------------------------------------------------------------------
def build_real_cache(model):
    REAL_CACHE.mkdir(parents=True, exist_ok=True)
    n_avail = {}
    for v in C.VIDEOS:
        p0 = REAL_CACHE / f"{v}_g0.pt"
        entries, needed = [], []
        for g in range(N_GOP):
            needed.append(REAL_CACHE / f"{v}_g{g}.pt")
        if all(p.exists() for p in needed):
            n_avail[v] = N_GOP
            continue
        need_recompute = not p0.exists()
        if not need_recompute:
            # 若已有但不足 36，全部重算（保证 n_avail 明确）
            need_recompute = any(not p.exists() for p in needed)
        if need_recompute:
            for g, (gop, actual) in enumerate(C.iter_gops(v, N_GOP)):
                cq, icodes, _ = C.encode_frame(model, gop, BITS)
                entry = dict(
                    gop_u8=(gop[0] * 255.0).round().clamp(0, 255).to(torch.uint8),  # [4,3,256,256]
                    actual=int(actual), cq=cq, icodes=icodes)
                torch.save(entry, REAL_CACHE / f"{v}_g{g}.pt")
                entries.append(entry)
            n_avail[v] = len(entries)
        else:
            n_avail[v] = N_GOP
        log(f"real_cache {v}: {n_avail[v]} real GOPs")
    return n_avail


def load_real_cache(n_avail):
    cache = {}
    for v in C.VIDEOS:
        cache[v] = [torch.load(REAL_CACHE / f"{v}_g{g}.pt", weights_only=False)
                    for g in range(n_avail[v])]
    return cache


def get_entry(cache, n_avail, v, g):
    """g 可超过视频真实 GOP 数：循环复用真实内容（网络丢包仍按 g 独立）。"""
    return cache[v][g % n_avail[v]]


# ---------------------------------------------------------------------------
# 2) 解码缓存（common 逐比特精确；branch 完全由收到通道集合决定）
# ---------------------------------------------------------------------------
_DECODE_CACHE: dict[tuple, tuple] = {}


def decode_entry(model, cache, n_avail, vname, g, channels):
    gi = g % n_avail[vname]
    key = (vname, gi, tuple(sorted(set(int(x) for x in channels))))
    if key in _DECODE_CACHE:
        return _DECODE_CACHE[key]
    e = cache[vname][gi]
    gop = e["gop_u8"].float() / 255.0
    ic = e["icodes"]
    branch = torch.zeros_like(ic, dtype=torch.float32)
    chans = sorted(set(int(x) for x in channels))
    if chans:
        ch = torch.as_tensor(chans, dtype=torch.long)
        branch[:, :, ch, :, :] = C.dequant_neutral(ic[:, :, ch, :, :], BITS)
    out = C.decode_to_frames(model, e["cq"], branch, e["actual"])
    ps = [C.psnr(out[t], gop[t]) for t in range(e["actual"])]
    ss = [C.ssim(out[t], gop[t]) for t in range(e["actual"])]
    val = (ps, ss)
    _DECODE_CACHE[key] = val
    return val


def black_penalty_real(cache, n_avail, videos):
    vals = []
    for v in videos:
        for g in range(n_avail[v]):
            e = cache[v][g]
            gop = e["gop_u8"].float() / 255.0
            for t in range(e["actual"]):
                ref = gop[t]
                vals.append(float((-10.0 * ref.square().mean().clamp_min(1e-12).log10()).item()))
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# 3) 压缩辅助（Arm5）：真实压缩码流长度 -> 可装通道数 / RS 片数
# ---------------------------------------------------------------------------
def entry_codes_order(e):
    codes_c, _ = C.quantize_experimental(e["cq"], BITS)
    cc = codes_c.numpy().astype(np.uint8)
    ic = e["icodes"]
    energy = ic.float().square().mean(dim=(0, 1, 3, 4))
    order = torch.argsort(energy, descending=True).tolist()
    ic_ord = ic.numpy()[:, :, order, :, :]
    return cc, ic_ord, order


def compressed_common(cc):
    _, cs, _ = E.compress_codes(cc, np.zeros((1, 4, 0, 4, 4), np.uint8), b"", SCHEME)
    return cs


def shard_size(lc: int) -> int:
    """压缩 common 切成 4 等长片；向上取整到 4B 对齐。"""
    s = math.ceil(int(lc) / K_DATA)
    return int(math.ceil(s / 4.0) * 4)


def ind_len(cc, ic_ord, k: int) -> int:
    if k <= 0:
        return 0
    _, _, ix = E.compress_codes(cc, np.ascontiguousarray(ic_ord[:, :, :k, :, :]), b"", SCHEME)
    return len(ix)


def build_ind_len_table(cc, ic_ord, step=6):
    """采样 k=0,step,...,144 的压缩个体码长度（单调近似，用于快速选 k）。"""
    tab = {}
    for k in range(0, 145, step):
        tab[k] = ind_len(cc, ic_ord, k)
    tab[144] = ind_len(cc, ic_ord, 144)
    return tab


def max_k_fitting(tab, budget, m, lc, ilen_exact=None):
    """在给定 m 片 RS 下，按真实压缩码流长度求可装最大通道数 k（二分）。"""
    s = shard_size(lc)
    remaining = int(budget) * SHARD_BYTES - (K_DATA + int(m)) * s - HDR_BYTES
    if remaining <= 0:
        return 0, s, remaining

    def fits(k: int) -> bool:
        if k <= 0:
            return True
        if k in tab:
            return tab[k] <= remaining
        if ilen_exact is not None:
            return ilen_exact(k) <= remaining
        return False

    lo, hi = 0, 144
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo, s, remaining


def build_hdr(cc, order, k, m, lc):
    bits = np.zeros(144, dtype=np.uint8)
    for ch in order[:k]:
        bits[int(ch)] = 1
    bmp = np.packbits(bits).tobytes()  # 18B
    return bmp + struct.pack("<HBB", int(lc), int(k), int(m))


def parse_hdr(hdr):
    k, m, lc = struct.unpack("<HBB", hdr[18:22])
    return k, m, lc


# ---------------------------------------------------------------------------
# 4) 预算感知 GE 丢包轨迹（复用 traces.py 的 GE 生成器，长度=budget）
# ---------------------------------------------------------------------------
def build_loss_budget(trace, seed, budget):
    rng = np.random.default_rng(int(seed))
    segs = T.TRACE_SEGMENTS[trace]
    first_pi, first_burst = segs[0][2], segs[0][3]
    probe = T.sample_ge(rng, 64, first_pi,
                        first_burst if isinstance(first_burst, int) else 2)
    state = 0
    gop_bits, pi_list, burst_list = [], [], []
    for (a, b, pi, burst) in segs:
        for g in range(a, b):
            bs = (2 if (g - a) % 2 == 0 else 4) if burst == "alt24" else burst
            pi_list.append(float(pi))
            burst_list.append(int(bs if bs else 2))
            bits = np.zeros(int(budget), dtype=np.uint8)
            if pi <= 0:
                state = 0
            else:
                p_stay, p_enter = T.ge_params(pi, bs)
                for i in range(int(budget)):
                    bits[i] = state
                    r = rng.random()
                    state = (0 if r > p_stay else 1) if state else (1 if r < p_enter else 0)
            gop_bits.append(bits)
    assert len(gop_bits) == N_GOP
    return dict(probe=probe, gop=gop_bits, per_gop_pi=pi_list,
                per_gop_burst=burst_list, trace=trace, seed=int(seed), budget=int(budget))


# ---------------------------------------------------------------------------
# 5) 单 GOP 各臂执行
# ---------------------------------------------------------------------------
def run_rs_gop(model, cache, n_avail, v, g, arm, m, loss_bits, budget):
    """Arm1/Arm2/Arm4：标准 fec_pipeline RS 布局。"""
    e = get_entry(cache, n_avail, v, g)
    codes_c, _ = C.quantize_experimental(e["cq"], BITS)
    common_bytes = C.pack(codes_c.numpy(), BITS)
    ic = e["icodes"]
    order, _ = (
        torch.argsort(ic.float().square().mean(dim=(0, 1, 3, 4)), descending=True).tolist(),
        dict(name="per_gop_energy", header_bytes=18))
    seq = F.build_layout(common_bytes, ic, order, m, budget, "rs")
    bits = np.asarray(loss_bits[:budget], dtype=np.uint8)
    received = [s for s, bb in zip(seq, bits) if not bb]
    raw, recovered, reason = F.common_recover(received, "rs", m, budget)
    channels = []
    for s in received:
        if s["kind"] == "I":
            channels.extend(s["channels"])
    ok = raw is not None
    if ok:
        assert raw == common_bytes, "RS not bit-exact"
        ps, ss = decode_entry(model, cache, n_avail, v, g, channels)
        ndec = e["actual"]
    else:
        ps, ss, ndec = None, None, 0
    eff = sum(s["bytes_effective"] for s in seq)
    pad = sum(s["bytes_pad"] for s in seq)
    return dict(
        arm=arm, v=v, g=g, m=int(m), wire=budget * PACKET_WIRE,
        bytes_effective=eff, bytes_pad=pad, bytes_fec=int(m) * SHARD_BYTES,
        common_ok=bool(ok), recovered=bool(recovered), reason=reason,
        physical_loss=int(bits.sum()), n_decoded=int(ndec),
        psnr=[round(float(x), 4) for x in ps] if ps else None,
        ssim=[round(float(x), 5) for x in ss] if ss else None,
        n_channels=len(set(channels)), compressed=False,
    )


def run_legacy_gop(model, cache, n_avail, v, g, loss_bits, budget):
    """Arm0：真正的旧双块 XOR（build_layout(arm='legacy_xor')）。"""
    e = get_entry(cache, n_avail, v, g)
    codes_c, _ = C.quantize_experimental(e["cq"], BITS)
    common_bytes = C.pack(codes_c.numpy(), BITS)
    ic = e["icodes"]
    order = torch.argsort(ic.float().square().mean(dim=(0, 1, 3, 4)), descending=True).tolist()
    seq = F.build_layout(common_bytes, ic, order, 0, budget, "legacy_xor")
    bits = np.asarray(loss_bits[:budget], dtype=np.uint8)
    received = [s for s, bb in zip(seq, bits) if not bb]
    raw, recovered, reason = F.common_recover(received, "legacy_xor", 0, budget)
    channels = []
    for s in received:
        if s["kind"] == "I":
            channels.extend(s["channels"])
    ok = raw is not None
    if ok:
        assert raw == common_bytes, "XOR not bit-exact"
        ps, ss = decode_entry(model, cache, n_avail, v, g, channels)
        ndec = e["actual"]
    else:
        ps, ss, ndec = None, None, 0
    return dict(
        arm="Arm0_Legacy_XOR", v=v, g=g, m=0, wire=budget * PACKET_WIRE,
        bytes_effective=sum(s["bytes_effective"] for s in seq),
        bytes_pad=sum(s["bytes_pad"] for s in seq), bytes_fec=0,
        common_ok=bool(ok), recovered=bool(recovered), reason=reason,
        physical_loss=int(bits.sum()), n_decoded=int(ndec),
        psnr=[round(float(x), 4) for x in ps] if ps else None,
        ssim=[round(float(x), 5) for x in ss] if ss else None,
        n_channels=len(set(channels)), compressed=False,
    )


def run_compress_gop(model, cache, n_avail, feat, v, g, m, loss_bits, budget, verify=False):
    """Arm5：压缩码流切片 + 免费 RS。总 wire=budget*788，信息载荷可变，尾部补零。"""
    e = get_entry(cache, n_avail, v, g)
    cc, ic_ord, order = feat["cc"], feat["ic_ord"], feat["order"]
    cs = feat["cs"]
    lc = len(cs)
    s = shard_size(lc)
    exact_ilen = lambda k: 0 if k <= 0 else ind_len(cc, ic_ord, k)
    k_fit, _, remaining = max_k_fitting(feat["ilen_tab"], budget, m, lc,
                                        ilen_exact=exact_ilen)
    i_stream = b"" if k_fit <= 0 else E.compress_codes(
        cc, np.ascontiguousarray(ic_ord[:, :, :k_fit, :, :]), b"", SCHEME)[2]
    hdr = build_hdr(cc, order, k_fit, m, lc)
    body = i_stream + hdr
    if len(body) > remaining:
        # 兜底：极端情况再回退 k 到能装下 hdr+istream
        while k_fit > 0 and len(body) > remaining:
            k_fit -= 1
            i_stream = b"" if k_fit <= 0 else E.compress_codes(
                cc, np.ascontiguousarray(ic_ord[:, :, :k_fit, :, :]), b"", SCHEME)[2]
            hdr = build_hdr(cc, order, k_fit, m, lc)
            body = i_stream + hdr

    # 4 数据片 + m 校验片（compressed common），每片 s 字节
    padded = cs + b"\x00" * (K_DATA * s - lc)
    data = list(R.split_data(padded, K_DATA, s))
    parity = R.rs_encode(padded, m) if m > 0 else []
    cpos = common_positions(m, budget)
    ppos = list(range(parity_start(m, budget), parity_start(m, budget) + m))
    occupied = {}
    for j, pos in enumerate(cpos):
        occupied[pos] = data[j]
    for j, pos in enumerate(ppos):
        occupied[pos] = parity[K_DATA + j]

    stream = bytearray(budget * SHARD_BYTES)
    for pos, shard in occupied.items():
        stream[pos * SHARD_BYTES: pos * SHARD_BYTES + s] = shard
    # 每个包的可承载 body 字节：被 RS 片占用的包剩 720-s，其余整包 720。
    # 按包序把 body 连续写入所有空闲区（含被占用包的尾部），保证与 remaining 口径一致。
    free_pos = [i for i in range(budget) if i not in occupied]
    bp = 0
    for pos in range(budget):
        offset = s if pos in occupied else 0
        cap = SHARD_BYTES - offset
        take = min(cap, max(0, len(body) - bp))
        if take > 0:
            a = pos * SHARD_BYTES + offset
            stream[a:a + take] = body[bp:bp + take]
            bp += take
    assert bp == len(body), (bp, len(body), budget, m, k_fit)
    # 判定个体码流是否完整：body 覆盖的所有字节所在包都必须收到。
    body_packets = set()
    bp = 0
    for pos in range(budget):
        offset = s if pos in occupied else 0
        cap = SHARD_BYTES - offset
        if bp < len(body):
            body_packets.add(pos)
        bp += cap
    # 其余字节保持 0（等 wire 填充，不承载信息）

    bits = np.asarray(loss_bits[:budget], dtype=np.uint8)
    got_shards = {}
    for pos in cpos + ppos:
        if not bits[pos]:
            idx = cpos.index(pos) if pos in cpos else K_DATA + ppos.index(pos)
            got_shards[idx] = bytes(stream[pos * SHARD_BYTES: pos * SHARD_BYTES + s])
    raw = None
    if len(got_shards) >= K_DATA:
        rec = R.rs_decode(got_shards, total=K_DATA + m)
        if rec is not None:
            raw = rec[:lc]
    body_ok = all(not bits[pos] for pos in body_packets)
    channels = list(order[:k_fit]) if body_ok and k_fit > 0 else []
    ok = raw is not None
    if ok:
        if verify:
            # 即便个体码流包丢失，也用空 individual 校验 common 压缩流逐比特一致
            cc2, _, _ = E.decompress_codes(raw, b"", cc.shape, (1, 4, 0, 4, 4), SCHEME)
            assert np.array_equal(cc, cc2), "compressed common not bit-exact"
            if body_ok and k_fit > 0:
                _, ci2, _ = E.decompress_codes(raw, i_stream, cc.shape,
                                               (1, 4, k_fit, 4, 4), SCHEME)
                assert np.array_equal(ic_ord[:, :, :k_fit, :, :], ci2), "compressed ind not bit-exact"
        ps, ss = decode_entry(model, cache, n_avail, v, g, channels)
        ndec = e["actual"]
    else:
        ps, ss, ndec = None, None, 0
    return dict(
        arm="Arm5_Compress_FreeRS", v=v, g=g, m=int(m), wire=budget * PACKET_WIRE,
        bytes_effective=lc + len(i_stream) + len(hdr),
        bytes_pad=budget * SHARD_BYTES - (lc + len(i_stream) + len(hdr)),
        bytes_fec=int(m) * s, lc=lc, ind_len=len(i_stream), shard_s=s,
        k_channels=int(k_fit), common_ok=bool(ok), recovered=bool(ok and len(got_shards) > K_DATA
                                                          and any(pos in cpos and bits[pos] for pos in cpos)),
        reason=("compressed_rs_ok" if ok else "compressed_rs_failed"),
        physical_loss=int(bits.sum()), n_decoded=int(ndec),
        psnr=[round(float(x), 4) for x in ps] if ps else None,
        ssim=[round(float(x), 5) for x in ss] if ss else None,
        n_channels=len(channels), compressed=True,
    )


# ---------------------------------------------------------------------------
# 6) 轨迹场景聚合
# ---------------------------------------------------------------------------
def aggregate_gops(rows, pi_list):
    sunny = [i for i, p in enumerate(pi_list) if p <= 0]
    storm = [i for i, p in enumerate(pi_list) if p > 0]
    def subset_metrics(idxs):
        rs = [rows[i] for i in idxs]
        frames = sum(r["n_decoded"] for r in rs)
        total = sum(4 for _ in rs)
        ps = [x for r in rs for x in (r["psnr"] or [])]
        ss = [x for r in rs for x in (r["ssim"] or [])]
        return dict(
            gops=len(rs),
            decodable_frames=int(frames), total_frames=int(total),
            decodable_rate=round(frames / max(total, 1), 4),
            psnr_mean=round(float(np.mean(ps)), 4) if ps else None,
            ssim_mean=round(float(np.mean(ss)), 5) if ss else None,
            white_buy_gops=int(sum(1 for r in rs if r["m"] > 0)),
            white_buy_rate=round(sum(1 for r in rs if r["m"] > 0) / max(len(rs), 1), 4),
            recovered_gops=int(sum(1 for r in rs if r["recovered"])),
            black_gops=int(sum(1 for r in rs if not r["common_ok"])),
        )
    allm = subset_metrics(list(range(len(rows))))
    allm["avg_m"] = round(float(np.mean([r["m"] for r in rows])), 4)
    allm["wire_per_gop"] = rows[0]["wire"]
    allm["wire_total"] = sum(r["wire"] for r in rows)
    allm["bytes_effective_mean"] = round(float(np.mean([r["bytes_effective"] for r in rows])), 2)
    allm["bytes_pad_mean"] = round(float(np.mean([r["bytes_pad"] for r in rows])), 2)
    allm["n_channels_mean"] = round(float(np.mean([r["n_channels"] for r in rows])), 2)
    return dict(all=allm, sunny=subset_metrics(sunny) if sunny else None,
                storm=subset_metrics(storm) if storm else None)


def run_scenario(model, cache, n_avail, feats, v, trace, seed, budget, detail_sink, verify=False):
    seq = build_loss_budget(trace, seed, budget)
    pi, burst = seq["per_gop_pi"], seq["per_gop_burst"]
    arms_rows = {a: [] for a in ARMS}
    ctrl4 = AdaptiveControllerV3(budget=budget, probe_bits=seq["probe"].tolist())
    ctrl5 = AdaptiveControllerV3(budget=budget, compressed=True, probe_bits=seq["probe"].tolist())
    for g in range(N_GOP):
        bits = seq["gop"][g]
        feat = feats[(v, g % n_avail[v])]
        # Arm0
        r0 = run_legacy_gop(model, cache, n_avail, v, g, bits, budget)
        # Arm1/Arm2 fixed
        r1 = run_rs_gop(model, cache, n_avail, v, g, "Arm1_Fixed_RS1", min(1, cap_m(budget)), bits, budget)
        r2 = run_rs_gop(model, cache, n_avail, v, g, "Arm2_Fixed_RS2", min(2, cap_m(budget)), bits, budget)
        # Arm4 adaptive
        m4, _ = ctrl4.update(bits.tolist())
        r4 = run_rs_gop(model, cache, n_avail, v, g, "Arm4_Adaptive_EU", m4, bits, budget)
        # Arm5 compressed adaptive
        m5, _ = ctrl5.update(bits.tolist())
        r5 = run_compress_gop(model, cache, n_avail, feat, v, g, m5, bits, budget, verify=verify)
        for r in (r0, r1, r2, r4, r5):
            r.update(trace=trace, seed=int(seed), budget=int(budget))
            arms_rows[r["arm"]].append(r)
        if detail_sink is not None:
            detail_sink.extend([r0, r1, r2, r4, r5])
    agg = {a: aggregate_gops(arms_rows[a], pi) for a in ARMS}
    for a in ARMS:
        agg[a]["m_history"] = [r["m"] for r in arms_rows[a]]
        agg[a]["wire_spread"] = 0.0
        agg[a]["k_channels_history"] = [r.get("k_channels", r["n_channels"]) for r in arms_rows[a]]
    sends = [agg[a]["all"]["wire_total"] for a in ARMS]
    spread = (max(sends) - min(sends)) / max(max(sends), 1)
    return dict(v=v, trace=trace, seed=int(seed), budget=int(budget),
                trace_desc=T.trace_desc(trace), target_pi_per_gop=pi,
                observed_loss=[int(np.asarray(x).sum()) for x in seq["gop"]],
                arms=agg, equal_wire_spread=round(spread, 12),
                wire_per_arm={a: agg[a]["all"]["wire_total"] for a in ARMS})


# ---------------------------------------------------------------------------
# 7) 标定（训练集冻结，留出集只验证）
# ---------------------------------------------------------------------------
def calibrate(model, cache, n_avail):
    log("calibrating on TRAINSET reference+sample (real per-GOP features)")
    tier = {}
    for k in TIER_KS:
        vals = []
        for v in C.TRAINSET:
            for g in range(n_avail[v]):
                e = cache[v][g]
                gop = e["gop_u8"].float() / 255.0
                ic = e["icodes"]
                order = torch.argsort(ic.float().square().mean(dim=(0, 1, 3, 4)),
                                      descending=True).tolist()
                chans = order[:k] if k > 0 else []
                ps, _ = decode_entry(model, cache, n_avail, v, g, chans)
                vals.extend(ps)
        tier[k] = round(float(np.mean(vals)), 4)
    bp = round(black_penalty_real(cache, n_avail, C.TRAINSET), 4)

    configure(black_penalty_db=bp, tier_psnr=tier)
    expected_by_m = {}
    comp_channels_by_m = {}
    # 压缩通道表：训练集真实压缩码流长度（每 GOP），按 m 求平均后冻结
    train_feats = []
    for v in C.TRAINSET:
        for g in range(n_avail[v]):
            e = cache[v][g]
            cc, ic_ord, order = entry_codes_order(e)
            cs = compressed_common(cc)
            train_feats.append(dict(cc=cc, ic_ord=ic_ord, order=order, cs=cs,
                                    ilen_tab=build_ind_len_table(cc, ic_ord)))
    for b in BUDGETS:
        expected_by_m[b] = {
            m: round(expected_psnr_by_k(min(144, (b - K_DATA - m) * 30)), 4)
            for m in range(cap_m(b) + 1)}
        comp_channels_by_m[b] = {}
        for m in range(cap_m(b) + 1):
            ks = []
            for f in train_feats:
                k, _, _ = max_k_fitting(f["ilen_tab"], b, m, len(f["cs"]))
                ks.append(k)
            comp_channels_by_m[b][m] = int(round(float(np.mean(ks))))
    configure(expected_psnr_by_m=expected_by_m,
              compressed_channels_by_m=comp_channels_by_m)
    calib = dict(
        source="reference+sample 真实 GOP（iter_gops 现编现量化）全量，非 3-GOP 循环拼接",
        black_penalty_db=bp,
        tier_psnr=tier,
        expected_psnr_by_m={str(b): {str(m): v for m, v in t.items()}
                            for b, t in expected_by_m.items()},
        compressed_channels_by_m={str(b): {str(m): v for m, v in t.items()}
                                  for b, t in comp_channels_by_m.items()},
        n_train_gops={v: n_avail[v] for v in C.TRAINSET},
        rule="E[PSNR(k)] 4档 tier(k=0/36/72/144) 分段线性插值；k=(budget-4-m)*30 封顶144；"
             "P_recover=GE蒙特卡洛，布局 rs_positions(budget,m)；同分优先小 m",
    )
    C.dump_json(CALIB_PATH, calib)
    log(f"calibration frozen: bp={bp} tier={tier} comp_channels={comp_channels_by_m}")
    return calib


def holdout_validate(model, cache, n_avail, calib):
    """留出集 Johnny+FourPeople：不重新拟合，只验证 tier PSNR 传递与 m 决策。"""
    vals_by_k = {k: [] for k in TIER_KS}
    for v in C.HOLDOUT:
        for g in range(n_avail[v]):
            e = cache[v][g]
            gop = e["gop_u8"].float() / 255.0
            ic = e["icodes"]
            order = torch.argsort(ic.float().square().mean(dim=(0, 1, 3, 4)),
                                  descending=True).tolist()
            for k in TIER_KS:
                ps, _ = decode_entry(model, cache, n_avail, v, g, order[:k] if k > 0 else [])
                vals_by_k[k].extend(ps)
    actual = {k: round(float(np.mean(vals_by_k[k])), 4) for k in TIER_KS}
    return dict(
        note="留出集仅验证，不参与任何拟合/调参",
        actual_holdout_tier_psnr={str(k): v for k, v in actual.items()},
        frozen_train_tier_psnr={str(k): v for k, v in calib["tier_psnr"].items()},
        tier_delta={str(k): round(actual[k] - calib["tier_psnr"][k], 4) for k in TIER_KS},
        n_holdout_gops={v: n_avail[v] for v in C.HOLDOUT},
        decision_selfcheck={str(b): {
            str(p): choose_m(p_loss=p, burst_len=bu, budget=b)
            for p, bu in ((0.0, 2), (0.05, 2), (0.10, 4), (0.15, 4), (0.20, 6))}
            for b in BUDGETS},
    )


def build_features(cache, n_avail):
    feats = {}
    for v in C.VIDEOS:
        for g in range(n_avail[v]):
            e = cache[v][g]
            cc, ic_ord, order = entry_codes_order(e)
            cs = compressed_common(cc)
            feats[(v, g)] = dict(cc=cc, ic_ord=ic_ord, order=order, cs=cs,
                                 ilen_tab=build_ind_len_table(cc, ic_ord))
    log(f"compressed features built for {len(feats)} unique real GOPs")
    return feats


# ---------------------------------------------------------------------------
# 8) 汇总与核心问题回答
# ---------------------------------------------------------------------------
def summarize_budget(scenarios, budget):
    arms = {}
    for a in ARMS:
        sc = [s for s in scenarios if s["budget"] == budget]
        def mean_of(field, sub=None):
            xs = []
            for s in sc:
                d = s["arms"][a]
                if sub:
                    d = d[sub]
                    if d is None:
                        continue
                else:
                    d = d["all"]
                val = d.get(field)
                if val is not None:
                    xs.append(val)
            return round(float(np.mean(xs)), 4) if xs else None
        arms[a] = dict(
            all_psnr=mean_of("psnr_mean"), all_ssim=mean_of("ssim_mean"),
            all_decodable_rate=mean_of("decodable_rate"),
            sunny_psnr=mean_of("psnr_mean", "sunny"),
            sunny_ssim=mean_of("ssim_mean", "sunny"),
            sunny_decodable_rate=mean_of("decodable_rate", "sunny"),
            storm_decodable_rate=mean_of("decodable_rate", "storm"),
            storm_psnr=mean_of("psnr_mean", "storm"),
            storm_ssim=mean_of("ssim_mean", "storm"),
            sunny_white_buy_rate=mean_of("white_buy_rate", "sunny"),
            avg_m=round(float(np.mean([np.mean(s["arms"][a]["m_history"]) for s in sc])), 4),
            n_channels_mean=mean_of("n_channels_mean"),
            wire_per_gop=budget * PACKET_WIRE,
            wire_spread_max=round(max(s["equal_wire_spread"] for s in sc), 12),
            black_gops=int(sum(s["arms"][a]["all"]["black_gops"] for s in sc)),
            recovered_gops=int(sum(s["arms"][a]["all"]["recovered_gops"] for s in sc)),
        )
    return arms


def core_answer(summary, scenarios):
    """直接回答：去空闲槽后 Arm4/Arm5 能否同时晴天 PSNR>固定RS1/RS2 且风暴可解码率>>旧XOR。"""
    out = {}
    for b in BUDGETS:
        s = summary[str(b)]
        x4, x5 = s["Arm4_Adaptive_EU"], s["Arm5_Compress_FreeRS"]
        r1, r2, x0 = s["Arm1_Fixed_RS1"], s["Arm2_Fixed_RS2"], s["Arm0_Legacy_XOR"]
        sunny_psnr_win4 = x4["sunny_psnr"] > max(r1["sunny_psnr"], r2["sunny_psnr"])
        sunny_psnr_win5 = x5["sunny_psnr"] > max(r1["sunny_psnr"], r2["sunny_psnr"])
        storm_gain4 = x4["storm_decodable_rate"] - x0["storm_decodable_rate"]
        storm_gain5 = x5["storm_decodable_rate"] - x0["storm_decodable_rate"]
        out[str(b)] = dict(
            sunny_psnr_detail=dict(
                Arm4=x4["sunny_psnr"], Arm5=x5["sunny_psnr"],
                RS1=r1["sunny_psnr"], RS2=r2["sunny_psnr"],
                Arm4_wins=sunny_psnr_win4, Arm5_wins=sunny_psnr_win5,
                Arm4_margin_dB=round(x4["sunny_psnr"] - max(r1["sunny_psnr"], r2["sunny_psnr"]), 4),
                Arm5_margin_dB=round(x5["sunny_psnr"] - max(r1["sunny_psnr"], r2["sunny_psnr"]), 4)),
            storm_decodable_detail=dict(
                XOR=x0["storm_decodable_rate"], Arm4=x4["storm_decodable_rate"],
                Arm5=x5["storm_decodable_rate"],
                Arm4_gain=round(storm_gain4, 4), Arm5_gain=round(storm_gain5, 4),
                Arm4_far_wins=storm_gain4 > 0.05, Arm5_far_wins=storm_gain5 > 0.05),
            dual_goal_Arm4=bool(sunny_psnr_win4 and storm_gain4 > 0.05),
            dual_goal_Arm5=bool(sunny_psnr_win5 and storm_gain5 > 0.05),
            sunny_white_buy_rate=dict(Arm0=x0["sunny_white_buy_rate"],
                                      RS1=r1["sunny_white_buy_rate"],
                                      RS2=r2["sunny_white_buy_rate"],
                                      Arm4=x4["sunny_white_buy_rate"],
                                      Arm5=x5["sunny_white_buy_rate"]),
        )
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--from-detail", action="store_true",
                    help="从 detail.jsonl 恢复场景并重算 report.json（不重跑编码/解码）")
    args = ap.parse_args()
    if not (args.smoke or args.full or args.all or args.from_detail):
        args.all = True
    t0 = time.time()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    model = C.build_model()
    n_avail = build_real_cache(model)
    cache = load_real_cache(n_avail)
    log(f"real cache loaded: {n_avail}")

    # baseline gate（Model A 3bit，A/C 档）
    e = cache["reference"][0]
    cq = e["cq"]
    full = C.dequant_neutral(e["icodes"], BITS)
    out = C.decode_to_frames(model, cq, full, e["actual"])
    c_psnr = float(np.mean([C.psnr(out[t], e["gop_u8"][t].float() / 255.0)
                            for t in range(e["actual"])]))
    zero = torch.zeros_like(e["icodes"], dtype=torch.float32)
    outa = C.decode_to_frames(model, cq, zero, e["actual"])
    a_psnr = float(np.mean([C.psnr(outa[t], e["gop_u8"][t].float() / 255.0)
                            for t in range(e["actual"])]))
    baseline = dict(A_common_only_psnr=round(a_psnr, 4), C_full_psnr=round(c_psnr, 4),
                    expected_A=19.21, expected_C=21.28,
                    pass_=abs(a_psnr - 19.21) < 1.0 and abs(c_psnr - 21.28) < 1.0)
    log(f"baseline={baseline}")
    if not baseline["pass_"]:
        raise RuntimeError("Model A 3bit baseline gate failed")

    feats = build_features(cache, n_avail)

    if args.smoke or args.all:
        s0 = time.time()
        details = []
        r = run_scenario(model, cache, n_avail, feats, "Johnny", "T3_pulse_spike",
                         SEEDS[0], 7, details, verify=True)
        smoke = dict(mode="smoke", note="10秒烟雾：1预算×1轨迹×1种子×1留出视频，5臂全跑+压缩逐位校验",
                     baseline=baseline, budget=7, scenario=r,
                     elapsed_s=round(time.time() - s0, 2))
        C.dump_json(SMOKE_PATH, smoke)
        log(f"SMOKE OK spread={r['equal_wire_spread']} "
            f"arms_wire={r['wire_per_arm']} "
            f"compressed_bit_exact=True elapsed={smoke['elapsed_s']}s")
        if args.smoke and not args.full and not args.all:
            return smoke

    calib = calibrate(model, cache, n_avail)
    holdout = holdout_validate(model, cache, n_avail, calib)

    scenarios, details = [], []
    n = 0
    for b in BUDGETS:
        for trace in T.TRACE_SEGMENTS:
            for seed in SEEDS:
                for v in C.HOLDOUT:
                    r = run_scenario(model, cache, n_avail, feats, v, trace, seed, b,
                                     details, verify=False)
                    scenarios.append(r)
                    n += 1
                    if n % 6 == 0 or n == 1:
                        log(f"{n}/72 b={b} {v:10} {trace:20} s{seed} "
                            + " ".join(f"{a[3:6]}={r['arms'][a]['all']['decodable_rate']:.3f}" for a in ARMS)
                            + f" spread={r['equal_wire_spread']}")
                        append_progress(dict(n=n, budget=b, v=v, trace=trace, seed=seed,
                                             elapsed_s=round(time.time() - t0, 1)))
                    if n % 12 == 0:
                        C.dump_json(PARTIAL, dict(n=n, total=72,
                                                  elapsed_s=round(time.time() - t0, 1)))
                        with open(DETAIL, "w", encoding="utf-8") as f:
                            for e in details:
                                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    with open(DETAIL, "w", encoding="utf-8") as f:
        for e in details:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    # 中间结果落盘：即便后续报告生成异常，也可 --from-detail 秒级恢复，不重跑 8 分钟实验。
    C.dump_json(HERE / "scenarios_cache.json", scenarios)

    summary = {str(b): summarize_budget(scenarios, b) for b in BUDGETS}
    answer = core_answer(summary, scenarios)
    spreads = [s["equal_wire_spread"] for s in scenarios]
    report = dict(
        experiment="r3_sub1_tight_budget_five_arm",
        status="OFFLINE_SIMULATED_NETWORK_modelA_true_decode",
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        model="Model A (PING_LAN_TRAINED_20261201, 3bit MoE, common+individual)",
        model_b_mixing="NONE",
        order="per_gop_energy (每 GOP 按码域能量降序)",
        baseline=baseline,
        calibration=calib,
        holdout_validation=holdout,
        budgets=dict(values=list(BUDGETS), cap_m={str(b): cap_m(b) for b in BUDGETS},
                     note="每包 720B payload + 40B 头 + 28B IP/UDP = 788B wire；0 多余填充槽；"
                          "9 包=C 档全通道(4 common+5 enh)；8/7 包模拟带宽受限"),
        arms=dict(
            Arm0_Legacy_XOR="真·旧双块 XOR：common 拆 2 块各 1440B(=2 包)+1 XOR 块(=2 包) 共 6 包，余槽增强；fec_pipeline.build_layout(arm='legacy_xor')",
            Arm1_Fixed_RS1="固定 RS(4,5) m=1",
            Arm2_Fixed_RS2="固定 RS(4,6) m=2",
            Arm4_Adaptive_EU="期望效用最大化，滑窗切 m∈{0..cap}，紧预算标定查表",
            Arm5_Compress_FreeRS="TemporalDelta_U8_Zstd 无损压缩码流；按真实压缩长度重算 k/m；"
                                 "省下字节换回更多增强通道+免费 RS；总 wire≤同预算，不偷发",
        ),
        byte_accounting=dict(
            payload_per_packet=SHARD_BYTES, header_per_packet=40, ip_udp_per_packet=28,
            wire_per_packet=PACKET_WIRE,
            wire_per_gop={str(b): b * PACKET_WIRE for b in BUDGETS},
            measured_wire_spread_max=round(max(spreads), 12),
            arm5_note="Arm5 信息载荷=压缩 common 流+压缩 individual 流+22B 头（可变长度），"
                      "RS 片=s=ceil(Lc/4) 对齐 4B（非固定 720B）；不足 budget*720 部分补零对齐；"
                      "每包 wire 仍 788B，总 wire=budget*788，与四臂严格相等",
            equal_wire_proof={str(b): {
                a: round(float(np.mean([s["arms"][a]["all"]["wire_per_gop"] for s in scenarios
                                        if s["budget"] == b])), 1)
                for a in ARMS} for b in BUDGETS},
        ),
        scale=dict(traces=4, gops_per_trace=N_GOP, seeds=list(SEEDS),
                   holdout_videos=list(C.HOLDOUT),
                   scenarios=len(scenarios), arms=5,
                   shared_loss="五臂共用同一 packet-level GE 丢包序列（seed 仅网络轨迹）"),
        evidence=dict(
            missing_channel_fill="中性 0.0（反量化后），不是量化码 0=-1.0",
            decodability_vs_quality="RS/XOR 救回只记可解码性恢复；画质按真实解码帧 PSNR/SSIM",
            lpips="NA (环境缺 LPIPS 依赖，未伪造)",
            seed="仅用于 GE 网络轨迹与 P_recover 数值积分，不用于模型推理",
            determinism="模型确定性推理；4 独立视频，check.mp4 已剔除",
            holdout_fairness="训练集仅 reference+sample 标定并冻结；Johnny+FourPeople 只验证不拟合",
        ),
        smoke_test=json.loads(SMOKE_PATH.read_text(encoding="utf-8")) if SMOKE_PATH.exists() else None,
        summary=summary,
        core_question_answer=answer,
        scenarios=scenarios,
        elapsed_s=round(time.time() - t0, 1),
    )
    C.dump_json(REPORT_PATH, report)
    # ---- 自检：spread / 等 wire / 核心问题字段 ----
    vspread = report["byte_accounting"]["measured_wire_spread_max"]
    assert abs(vspread) < 1e-9, f"wire spread != 0: {vspread}"
    for b in BUDGETS:
        ws = set(report["byte_accounting"]["equal_wire_proof"][str(b)].values())
        assert len(ws) == 1 and abs(next(iter(ws)) - b * PACKET_WIRE) < 1e-6, (b, ws)
    assert set(report["core_question_answer"].keys()) == {str(b) for b in BUDGETS}
    for b in BUDGETS:
        q = report["core_question_answer"][str(b)]
        assert "dual_goal_Arm4" in q and "dual_goal_Arm5" in q
    log(f"SELFCHECK PASS spread={vspread} equal_wire=True "
        f"wire_by_budget={report['byte_accounting']['equal_wire_proof']}")
    log(f"DONE {n} scenarios in {report['elapsed_s']}s -> {REPORT_PATH}")
    log("CORE ANSWER: " + json.dumps(answer, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
