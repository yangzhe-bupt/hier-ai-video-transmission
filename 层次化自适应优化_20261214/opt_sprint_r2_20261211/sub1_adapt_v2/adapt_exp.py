"""r2 阶段A 子Agent1 主实验：4 长轨迹 x 3 种子 x 4 视频 x 4 控制器 + zlib 免费保护。

运行：
  python adapt_exp.py --smoke   # 1 GOP 烟雾测试
  python adapt_exp.py --full    # 全量

口径（与上一轮 sub3/final_combo 一致）：
  - Model A PING_LAN_TRAINED_20261201, BITS=3, per_gop_energy 序（tier_patch 唯一可行）；
  - 4 视频：reference/sample 调参，Johnny/FourPeople 留出；禁用 check.mp4；
  - 缺失通道反量化后填中性 0.0；common 不可解记黑屏（可解码性失败，非画质指标）；
  - 模型确定性推理；seed 只用于网络轨迹，所有臂共用；LPIPS=NA。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from collections import deque
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OVN = ROOT / "overnight_iter_20261210"
S3 = ROOT / "opt_sprint_20261211" / "sub3_fec_adapt"
for p in (str(HERE), str(OVN / "scripts"), str(S3)):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as C  # noqa: E402
from phase1_layering import ensure_cache, channel_energy, get_order  # noqa: E402
import rs_fec as R  # noqa: E402
import fec_pipeline as F  # noqa: E402
from adaptive.packets import pack  # noqa: E402
import controllers as K  # noqa: E402
import traces as T  # noqa: E402

BITS = F.BITS
BUDGET = T.BUDGET
GOP_MS = (1000.0 / 24.0) * 4
REPORT = HERE / "report.json"
DETAIL = HERE / "detail.jsonl"
SMOKE = HERE / "smoke_report.json"
PARTIAL = HERE / "partial_progress.json"
ARMS = list(K.CONTROLLERS)

# ---------------------------------------------------------------------------
# 解码缓存：common 恢复总是逐比特精确，branch 完全由收到的通道集合决定。
# 相同 (视频,GOP,通道集合) 复用解码结果，避免 48 场景重复推理。
# ---------------------------------------------------------------------------
_DECODE_CACHE: dict[tuple, tuple] = {}


def decode_entry(model, cache, vname, g, channels):
    key = (vname, g, tuple(sorted(set(channels))))
    if key in _DECODE_CACHE:
        return _DECODE_CACHE[key]
    entry = cache[vname][g % 3]
    ic = entry["icodes"][BITS]
    branch = torch.zeros_like(ic, dtype=torch.float32)
    if channels:
        ch = torch.as_tensor(sorted(set(channels)), dtype=torch.long)
        branch[:, :, ch, :, :] = C.dequant_neutral(ic[:, :, ch, :, :], BITS)
    out = C.decode_to_frames(model, entry["cq"][BITS], branch, entry["actual"])
    ps = [C.psnr(out[t], entry["gop"][0, t]) for t in range(entry["actual"])]
    ss = [C.ssim(out[t], entry["gop"][0, t]) for t in range(entry["actual"])]
    val = (ps, ss)
    _DECODE_CACHE[key] = val
    return val


def baseline_check(model, cache):
    e = cache["reference"][0]
    common_bytes = pack(C.quantize_experimental(e["cq"][BITS], BITS)[0].numpy(), BITS)
    cq = F.to_cq(common_bytes, e["cq"][BITS])
    full = C.dequant_neutral(e["icodes"][BITS], BITS)
    out = C.decode_to_frames(model, cq, full, e["actual"])
    full_psnr = float(np.mean([C.psnr(out[t], e["gop"][0, t]) for t in range(e["actual"])]))
    z = torch.zeros_like(e["icodes"][BITS], dtype=torch.float32)
    outa = C.decode_to_frames(model, cq, z, e["actual"])
    a_psnr = float(np.mean([C.psnr(outa[t], e["gop"][0, t]) for t in range(e["actual"])]))
    return dict(A_common_only_psnr=round(a_psnr, 4), C_full_psnr=round(full_psnr, 4),
                expected_A=19.21, expected_C=21.28,
                pass_=abs(a_psnr - 19.21) < 1.0 and abs(full_psnr - 21.28) < 1.0)


def order_fn(vname, g, ic):
    # per_gop_energy：tier_patch 中唯一满足 holdout 0 违例 + 4/4 全帧单调的可行配置
    return torch.argsort(channel_energy(ic), descending=True).tolist(), dict(
        name="per_gop_energy", header_bytes=18)


def run_one_gop(model, cache, vname, g, arm, m, loss_bits):
    """单 GOP：构造分片 -> 施加丢包 -> RS 恢复 -> 真解码（带缓存）。"""
    entry = cache[vname][g % 3]
    codes_c, _ = C.quantize_experimental(entry["cq"][BITS], BITS)
    common_bytes = pack(codes_c.numpy(), BITS)
    ic = entry["icodes"][BITS]
    order, _ = order_fn(vname, g, ic)
    seq = F.build_layout(common_bytes, ic, order, m, BUDGET, "rs")
    bits = np.asarray(loss_bits[:BUDGET], dtype=np.uint8)
    received = [s for s, b in zip(seq, bits) if not b]
    raw, recovered, reason = F.common_recover(received, "rs", m, BUDGET)
    channels = []
    for s in received:
        if s["kind"] == "I":
            channels.extend(s["channels"])
    common_ok = raw is not None
    if common_ok:
        # 校验 RS 恢复逐比特精确（可解码性 != 画质提升）
        assert raw == common_bytes, "RS bit-exactness violated"
        ps, ss = decode_entry(model, cache, vname, g, channels)
        ndec = entry["actual"]
    else:
        ps, ss, ndec = None, None, 0
    eff = sum(s["bytes_effective"] for s in seq)
    pad = sum(s["bytes_pad"] for s in seq)
    return dict(
        arm=arm, gop=g, m=m, wire=BUDGET * F.PACKET_WIRE,
        bytes_effective=eff, bytes_pad=pad,
        bytes_fec=m * F.SHARD_BYTES,
        common_ok=common_ok, recovered=bool(recovered), reason=reason,
        physical_loss=int(bits.sum()), n_decoded=ndec,
        psnr=[round(float(x), 4) for x in ps] if ps else None,
        ssim=[round(float(x), 5) for x in ss] if ss else None,
        n_channels_received=len(set(channels)),
    )


def aggregate(results):
    frames = sum(r["n_decoded"] for r in results)
    total = sum(4 for _ in results)
    ps = [v for r in results for v in (r["psnr"] or [])]
    ss = [v for r in results for v in (r["ssim"] or [])]
    return dict(
        decodable_frames=frames, total_frames=total,
        decodable_rate=round(frames / max(total, 1), 4),
        psnr_mean=round(float(np.mean(ps)), 4) if ps else None,
        ssim_mean=round(float(np.mean(ss)), 5) if ss else None,
        recovered_gops=sum(int(r["recovered"]) for r in results),
        black_gops=sum(int(not r["common_ok"]) for r in results),
        bytes_fec=sum(r["bytes_fec"] for r in results),
        bytes_pad=sum(r["bytes_pad"] for r in results),
        wire=sum(r["wire"] for r in results),
    )


def run_scenario(model, cache, vname, trace, seed, black_penalty, detail_sink):
    seq = T.build_loss_sequence(trace, seed)
    all_arms = {}
    for arm in ARMS:
        ctrl = K.CONTROLLERS[arm]
        state = {}
        window = deque(maxlen=2 * BUDGET)
        window.extend(seq["probe"].tolist())
        per_gop = []
        for g in range(T.N_GOP):
            d = ctrl(window, BUDGET, state, black_penalty=black_penalty)
            m = d["m"]
            r = run_one_gop(model, cache, vname, g, arm, m, seq["gop"][g])
            r.update(d)
            r.update(video=vname, trace=trace, seed=seed)
            per_gop.append(r)
            detail_sink.append(r)
            window.extend(seq["gop"][g].tolist())
        agg = aggregate(per_gop)
        agg["m_history"] = [r["m"] for r in per_gop]
        agg["p_hat_history"] = [r.get("p_hat") for r in per_gop]
        agg["wire_spread"] = 0.0  # 所有臂每 GOP 发 12 片 x 788B
        all_arms[arm] = agg
    sends = [all_arms[a]["wire"] for a in ARMS]
    spread = (max(sends) - min(sends)) / max(max(sends), 1)
    return dict(video=vname, trace=trace, seed=seed,
                trace_desc=T.trace_desc(trace),
                target_pi_per_gop=seq["per_gop_pi"],
                observed_loss=[int(np.asarray(x).sum()) for x in seq["gop"]],
                arms=all_arms, equal_wire_spread=round(spread, 12))


# ---------------------------------------------------------------------------
# zlib 免费买保护：C 档共 6354B（2880 common + 3456 individual + 18 头）
#   raw  : 原样发，任一 common 分片丢失即黑屏；
#   zlib : 整体压缩 common -> 4 片 -> RS(4,4+m) 加 m 片校验；
#          individual 整体压缩；用省下的字节买 1~2 片校验；增强通道一 channel 不砍；
#          总字节与 raw 严格相等（尾部 PAD 补齐）。
# ---------------------------------------------------------------------------
RAW_TOTAL = 2880 + 3456 + 18   # 未压缩 C 档码流：common + individual + order头
FP_PKT = 706                    # 9 x 706 = 6354，两臂等字节且等包数
FP_NPKT = 9


def _ind_bytes(entry, order):
    ic = entry["icodes"][BITS]
    codes = ic[:, :, order, :, :].numpy().reshape(-1).astype(np.uint8)
    packed = np.packbits(((codes[:, None] >> np.arange(BITS - 1, -1, -1)) & 1).reshape(-1)).tobytes()
    return packed[:3456]


def _shard_size(comp_common: bytes) -> int:
    return ((len(comp_common) + 3) // 4 + 3) // 4 * 4


def _fp_m(common: bytes, ind: bytes) -> tuple[int, int, int]:
    """冻结规则：zlib 省出的字节最多买 2 片 RS(4,4+m) 校验，增强通道一 channel 不砍。"""
    cc = zlib.compress(common, 6)
    s = _shard_size(cc)
    li = len(zlib.compress(ind, 6))
    savings = RAW_TOTAL - (len(cc) + li + 18)
    return max(0, min(2, savings // max(s, 1))), len(cc), s


def _fp_stream(common: bytes, ind: bytes, arm: str, m: int):
    """返回 (stream bytes 恰=RAW_TOTAL, items[(kind,meta,start,end)])。"""
    items, buf = [], bytearray()

    def put(kind, meta, data):
        a = len(buf)
        buf.extend(data)
        items.append((kind, meta, a, len(buf)))

    if arm == "raw_nofec":
        for i in range(4):
            put("C", i, common[i * 720:(i + 1) * 720])
        # individual 作为一个整体编码块（与 zlib 臂同口径：任一片丢失整块不可用），
        # 从而把两臂差异严格限制在 common 是否有 RS 保护上
        put("I", None, ind)
        put("H", None, b"\x00" * 18)
    else:
        cc = zlib.compress(common, 6)
        s = _shard_size(cc)
        ds = [cc[i * s:(i + 1) * s].ljust(s, b"\x00") for i in range(4)]
        for i, d in enumerate(ds):
            put("C", i, d)
        if m > 0:
            par = R.rs_encode(b"".join(ds), m)
            for j in range(m):
                put("P", 4 + j, par[4 + j])
        # individual 整体无损压缩：任一片丢失则整段不可用（保守口径，两臂按字节区间判定）
        put("I", None, zlib.compress(ind, 6))
        put("H", None, b"\x00" * 18)
        assert len(buf) <= RAW_TOTAL, (len(buf), RAW_TOTAL)
        put("PAD", None, b"\x00" * (RAW_TOTAL - len(buf)))
    assert len(buf) == RAW_TOTAL, (arm, len(buf))
    return bytes(buf), items


def _overlap(a: int, b: int, lost_ranges) -> bool:
    return any(x < b and y > a for x, y in lost_ranges)


def free_protection_one(model, cache, vname, g, arm, m, loss_bits):
    entry = cache[vname][g % 3]
    codes_c, _ = C.quantize_experimental(entry["cq"][BITS], BITS)
    common = pack(codes_c.numpy(), BITS)
    order, _ = order_fn(vname, g, entry["icodes"][BITS])
    ind = _ind_bytes(entry, order)
    stream, items = _fp_stream(common, ind, arm, m)
    bits = np.asarray(loss_bits[:FP_NPKT], dtype=np.uint8)
    lost = [(i * FP_PKT, min((i + 1) * FP_PKT, RAW_TOTAL))
            for i, b in enumerate(bits) if b]
    got, channels = {}, []
    for kind, meta, a, b in items:
        if _overlap(a, b, lost):
            continue
        if kind in ("C", "P"):
            got[meta] = stream[a:b]
        elif kind == "I":
            if meta is not None:       # raw：逐通道，缺失通道填中性 0.0
                channels.append(order[meta])
            else:                      # zlib：整体压缩，收到即全部 144 通道
                channels = list(order)
    raw = None
    if len(got) >= 4:
        rec = R.rs_decode({i: got[i] for i in sorted(got)[:4]}, total=4 + m)
        if rec is not None:
            raw = zlib.decompress(rec) if arm == "zlib_rs" else rec
    if raw is not None:
        assert raw == common, "zlib/RS not bit-exact"
        ps, ss = decode_entry(model, cache, vname, g, channels)
        ndec = entry["actual"]
    else:
        ps, ss, ndec = None, None, 0
    return dict(arm=arm, gop=g, m=m, wire=RAW_TOTAL, n_packets=FP_NPKT,
                common_ok=raw is not None, n_decoded=ndec,
                physical_loss=int(bits.sum()),
                psnr=[round(float(x), 4) for x in ps] if ps else None,
                ssim=[round(float(x), 5) for x in ss] if ss else None)


def run_free_protection(model, cache, tag, pi, burst, seeds, detail_sink):
    rows = []
    for si, seed in enumerate(seeds):
        for vi, v in enumerate(C.VIDEOS):
            # 两臂共用同一逐包丢包序列：rng 仅由 seed/trace/video 决定（确定性）
            rng = np.random.default_rng(seed + 1009 * vi + int(pi * 1000))
            state = 1 if rng.random() < pi else 0
            p_stay, p_enter = T.ge_params(pi, burst) if pi > 0 else (0.0, 0.0)
            bits_by_gop = []
            for g in range(T.N_GOP):
                bits = np.zeros(FP_NPKT, dtype=np.uint8)
                if pi > 0:
                    for i in range(FP_NPKT):
                        bits[i] = state
                        r = rng.random()
                        state = (0 if r > p_stay else 1) if state else (1 if r < p_enter else 0)
                bits_by_gop.append(bits)
            per_arm = {}
            for arm in ("raw_nofec", "zlib_rs"):
                per_gop, m_used = [], []
                for g, bits in enumerate(bits_by_gop):
                    e = cache[v][g % 3]
                    ord_, _ = order_fn(v, g, e["icodes"][BITS])
                    ind = _ind_bytes(e, ord_)
                    cc, _ = C.quantize_experimental(e["cq"][BITS], BITS)
                    common = pack(cc.numpy(), BITS)
                    m, _, _ = _fp_m(common, ind) if arm == "zlib_rs" else (0, 0, 0)
                    m_used.append(m)
                    r = free_protection_one(model, cache, v, g, arm, m, bits.tolist())
                    r.update(video=v, trace=tag, seed=seed)
                    per_gop.append(r)
                    detail_sink.append(dict(kind="free_protect", **r))
                frames = sum(x["n_decoded"] for x in per_gop)
                ps = [y for x in per_gop for y in (x["psnr"] or [])]
                ss = [y for x in per_gop for y in (x["ssim"] or [])]
                per_arm[arm] = dict(
                    m_history=m_used, m_mean=round(float(np.mean(m_used)), 3),
                    decodable_rate=round(frames / (T.N_GOP * 4), 4),
                    psnr_mean=round(float(np.mean(ps)), 4) if ps else None,
                    ssim_mean=round(float(np.mean(ss)), 5) if ss else None,
                    black_gops=sum(int(not x["common_ok"]) for x in per_gop),
                    wire_per_gop=RAW_TOTAL,
                )
            rows.append(dict(video=v, seed=seed,
                             raw=per_arm["raw_nofec"], zlib=per_arm["zlib_rs"]))
    return rows


def win_loss(rows, arm_a, arm_b, key="psnr_mean"):
    d = []
    for r in rows:
        a = next(x for x in r if x["arm"] == arm_a and x["video"] == r["video"])
        b = next(x for x in r if x["arm"] == arm_b and x["video"] == r["video"])
        if a[key] is not None and b[key] is not None:
            d.append(a[key] - b[key])
    if not d:
        return dict(n=0)
    return dict(n=len(d), mean_delta=round(float(np.mean(d)), 4),
                wins=sum(1 for x in d if x > 1e-6),
                losses=sum(1 for x in d if x < -1e-6),
                ties=sum(1 for x in d if abs(x) <= 1e-6))


def summarize(scenarios):
    """胜负统计 + 脉冲轨迹风暴后回落延迟。"""
    stats = {}
    for arm in ARMS:
        stats[arm] = dict(
            decodable_rate=round(float(np.mean([r["arms"][arm]["decodable_rate"] for r in scenarios])), 4),
            psnr_mean=round(float(np.mean([r["arms"][arm]["psnr_mean"] for r in scenarios
                                           if r["arms"][arm]["psnr_mean"] is not None])), 4),
            black_gops=sum(r["arms"][arm]["black_gops"] for r in scenarios),
            avg_m=round(float(np.mean([np.mean(r["arms"][arm]["m_history"]) for r in scenarios])), 3),
        )
    # pulse 轨迹：风暴结束（pi 从>0 变 0）后 m 回落到 0 的 GOP 延迟
    fall = {}
    for arm in ARMS:
        lags = []
        for r in scenarios:
            if not r["trace"].startswith("T3"):
                continue
            pi = r["target_pi_per_gop"]
            mh = r["arms"][arm]["m_history"]
            for g in range(1, T.N_GOP):
                if pi[g - 1] > 0 and pi[g] == 0:
                    peak = max(mh[g - 3:g + 1]) if g >= 3 else mh[g - 1]
                    if peak == 0:
                        lags.append(0)
                        continue
                    lag = next((k - g for k in range(g, T.N_GOP) if mh[k] == 0), None)
                    if lag is not None:
                        lags.append(lag)
        fall[arm] = dict(n=len(lags), mean_lag_gops=round(float(np.mean(lags)), 3) if lags else None,
                         max_lag_gops=int(max(lags)) if lags else None,
                         lags=lags)
    return dict(arms=stats, pulse_fall_lag=fall)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    model = C.build_model()
    cache = ensure_cache(model)

    black_penalty = K.black_screen_penalty_db([cache[v][0]["gop"] for v in C.TRAINSET])
    base = baseline_check(model, cache)
    print(f"[S1A] baseline={base} black_penalty={black_penalty:.4f}dB", flush=True)
    if not base["pass_"]:
        raise RuntimeError("baseline A/C gate failed")

    if args.smoke:
        details = []
        r = run_scenario(model, cache, "reference", "T3_pulse_spike",
                         T.SEEDS[0], black_penalty, details)
        smoke = dict(mode="smoke", gops=T.N_GOP, baseline=base,
                     black_penalty_db=round(black_penalty, 4),
                     scenario=r, elapsed_s=round(time.time() - t0, 2))
        C.dump_json(SMOKE, smoke)
        print("[S1A] smoke done:", {a: r["arms"][a]["m_history"][:12] for a in ARMS}, flush=True)
        return smoke

    scenarios, details = [], []
    n = 0
    for trace in T.TRACE_SEGMENTS:
        for seed in T.SEEDS:
            for v in C.VIDEOS:
                r = run_scenario(model, cache, v, trace, seed, black_penalty, details)
                scenarios.append(r)
                n += 1
                print(f"[S1A] {n}/48 {v:11} {trace:22} s{seed} "
                      + " ".join(f"{a[3:6]}={r['arms'][a]['decodable_rate']:.3f}" for a in ARMS)
                      + f" spread={r['equal_wire_spread']}", flush=True)
                if n % 12 == 0:
                    C.dump_json(PARTIAL, dict(n=n, elapsed_s=round(time.time() - t0, 1)))
                    with open(DETAIL, "w", encoding="utf-8") as f:
                        for e in details:
                            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    # zlib 免费保护：无丢包画质零损失 + 有丢包可解码率提升
    fp_noloss = run_free_protection(model, cache, "no_loss", 0.0, 2,
                                    T.SEEDS[:1], details)
    fp_loss10 = run_free_protection(model, cache, "ge10_b4", 0.10, 4,
                                    T.SEEDS, details)
    fp_loss20 = run_free_protection(model, cache, "ge20_b6", 0.20, 6,
                                    T.SEEDS, details)

    with open(DETAIL, "w", encoding="utf-8") as f:
        for e in details:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    summary = summarize(scenarios)
    spreads = [r["equal_wire_spread"] for r in scenarios]
    fp_keys = [("no_loss", fp_noloss), ("ge10_b4", fp_loss10), ("ge20_b6", fp_loss20)]
    fp_summary = {}
    for name, rows in fp_keys:
        # rows: dict(video, seed, raw={...}, zlib={...})
        raw_p = [r["raw"]["psnr_mean"] for r in rows if r["raw"]["psnr_mean"] is not None]
        z_p = [r["zlib"]["psnr_mean"] for r in rows if r["zlib"]["psnr_mean"] is not None]
        raw_d = [r["raw"]["decodable_rate"] for r in rows]
        z_d = [r["zlib"]["decodable_rate"] for r in rows]
        fp_summary[name] = dict(
            raw_psnr_mean=round(float(np.mean(raw_p)), 4) if raw_p else None,
            zlib_psnr_mean=round(float(np.mean(z_p)), 4) if z_p else None,
            psnr_delta=round(float(np.mean(z_p) - np.mean(raw_p)), 4) if z_p and raw_p else None,
            raw_decodable_rate=round(float(np.mean(raw_d)), 4),
            zlib_decodable_rate=round(float(np.mean(z_d)), 4),
            decodable_gain=round(float(np.mean(z_d) - np.mean(raw_d)), 4),
            m_mean=round(float(np.mean([r["zlib"]["m_mean"] for r in rows])), 3),
            per_video=[dict(video=r["video"], seed=r["seed"],
                            m=r["zlib"]["m_history"][0],
                            raw_psnr=r["raw"]["psnr_mean"],
                            zlib_psnr=r["zlib"]["psnr_mean"],
                            raw_dec=r["raw"]["decodable_rate"],
                            zlib_dec=r["zlib"]["decodable_rate"]) for r in rows],
        )

    report = dict(
        experiment="r2_sub1_adaptive_protection_v2",
        status="OFFLINE_SIMULATED_NETWORK_modelA_true_decode",
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        model="Model A (PING_LAN_TRAINED_20261201, 3bit MoE, common+individual)",
        model_b_mixing="NONE",
        order="per_gop_energy (tier_patch 唯一可行配置)",
        baseline=base,
        calibration=dict(
            black_screen_penalty_db=round(black_penalty, 4),
            source="reference+sample 全黑输出 vs 真值帧 PSNR 均值（冻结，留出集不参与）",
            expected_psnr_by_k={str(k): round(v, 4) for k, v in K.TRAIN_PSNR_BY_K.items()},
            expected_psnr_by_m_12pkt={str(m): round(K.expected_psnr_for_m(m, 12), 4)
                                      for m in K.M_VALUES},
            p_recover_model="RS(4,4+m) 蒙特卡洛 1024 样本，GE(p,burst)，布局 C@[0,2,4,6]+P@[8,8+m)",
        ),
        evidence=dict(
            decodability_only="黑屏救回仅记可解码性恢复，严禁称画质提升",
            lpips="NA (environment missing)",
            seed="仅用于 GE 网络轨迹；4 臂与 raw/zlib 对照共用同一 seed 与同一丢包序列",
            determinism="模型确定性推理，无多 seed 伪造",
            videos="4 独立视频；check.mp4 已剔除（与 reference 同 SHA256）",
            missing_channel_fill="中性 0.0（反量化后），不是量化码 0=-1.0",
        ),
        byte_accounting=dict(
            per_packet_payload_bytes=F.SHARD_BYTES,
            per_packet_wire_bytes=F.PACKET_WIRE,
            wire_per_gop=BUDGET * F.PACKET_WIRE,
            equal_wire_spread_max=round(max(spreads), 12),
            note="4 臂每 GOP 发 12 片 x 720B payload + 40B 头 + 28B IP/UDP=9456B，spread=0",
            free_protect_total_bytes=RAW_TOTAL,
        ),
        traces=dict(n_gop=T.N_GOP, gop_ms=GOP_MS, budget_packets=BUDGET,
                    seeds=list(T.SEEDS),
                    definitions={k: dict(desc=T.trace_desc(k), segments=v)
                                 for k, v in T.TRACE_SEGMENTS.items()},
                    ge_params_selfcheck=T.empirical_ge_check()),
        controllers={a: {
            "Arm1_Fixed_RS2": "固定 RS(4,6) m=2",
            "Arm2_Old_Threshold": "上一轮阈值：<2%->0; 2-8%->1/2; >=8%->3/4",
            "Arm3_Hysteresis_FastDecay": "连续丢包立刻升；连续 2 GOP p<1% 快速回落 m=0",
            "Arm4_Expected_Utility": "argmax_m P_rec(m)*E[PSNR(budget-m)]+(1-P_rec)*BlackPenalty",
        }[a] for a in ARMS},
        summary=summary,
        free_protection=dict(
            rule="zlib 无损压缩 C 档 common+individual；省出的字节买最多 2 片 RS(4,4+m) 校验，增强通道 144 个一 channel 不砍；总字节严格=6354B",
            summary=fp_summary,
            no_loss=fp_noloss, ge10_b4=fp_loss10, ge20_b6=fp_loss20,
        ),
        scenarios=scenarios,
        elapsed_s=round(time.time() - t0, 1),
    )
    # 最优控制器：留出集 decodable_rate 优先，其次脉冲回落延迟，再次 average m 低
    holdout = [r for r in scenarios if r["video"] in C.HOLDOUT]
    holdout_scores = {
        a: (round(float(np.mean([r["arms"][a]["decodable_rate"] for r in holdout])), 4),
            summary["pulse_fall_lag"][a]["mean_lag_gops"],
            summary["arms"][a]["avg_m"]) for a in ARMS}
    report["best_controller"] = dict(
        holdout_decodable_by_arm=holdout_scores,
        winner=max(ARMS, key=lambda a: (holdout_scores[a][0],
                                        -(holdout_scores[a][1] or 99),
                                        -holdout_scores[a][2])),
        rule="留出集可解码率优先；同分看脉冲风暴后回落更快；再看平均 m 更低（少白买）",
    )
    C.dump_json(REPORT, report)
    print(f"[S1A] DONE {n} scenarios + free-protect in {report['elapsed_s']}s -> {REPORT}", flush=True)
    print(json.dumps(report["best_controller"], ensure_ascii=False, indent=2), flush=True)
    print(json.dumps(fp_summary, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
