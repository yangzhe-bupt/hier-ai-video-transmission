"""子 Agent3 主实验：RS-UEP + 跨包交织 + 新版 Adaptive-Joint。

48 场景 = 4 视频 × 12 轨迹（GE 5/10/20% × 突发 2/4/8 + 3 条阶跃/锯齿带宽）。
五臂（前四臂为正式对照，legacy_xor 为旧双块 XOR 参照）：
  fixed_full / layered_nofec / fixed_bl_rs / adaptive_joint_rs / legacy_xor
严格等实发总字节：每 GOP 每臂发相同个数 720B 分片，wire spread 恒 0。
Model A 真解码；丢包只来自 GE 轨迹 seed，四臂共用；模型确定性推理。
救回黑屏只记"可解码性恢复"，不写画质提升。LPIPS=NA。

运行：
  python phase3_rs_adapt.py --smoke    # 1 GOP 烟雾测试
  python phase3_rs_adapt.py --full     # 全量
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OVERNIGHT = Path("E:/PING_6G_AI_Codec_20261209/overnight_iter_20261210/scripts")
sys.path.insert(0, str(OVERNIGHT))

import common as C  # noqa: E402
from net_traces import build_trace_library, sample_ge_loss, capacity_at  # noqa: E402
from phase1_layering import (ensure_cache, get_order, channel_energy,  # noqa: E402
                             build_global_static_order)
import rs_fec as R  # noqa: E402
import fec_pipeline as F  # noqa: E402
from adaptive.packets import pack  # noqa: E402

BITS = F.BITS
N_GOP = 3
FRAME_MS = 1000.0 / 24.0
GOP_MS = FRAME_MS * 4
ARMS = ["fixed_full", "layered_nofec", "fixed_bl_rs", "adaptive_joint_rs", "legacy_xor"]
FORMAL_ARMS = ARMS[:4]
EVENT_COLS = ["app_drop", "not_observed", "ctrl_unsent", "physical_loss"]
OUT = HERE / "report.json"
PARTIAL = HERE / "partial_progress.json"
EVENTS = HERE / "events.jsonl"


def budget_packets(spec, g):
    if spec["kind"] == "loss":
        return F.LOSS_TRACK_BUDGET
    phases = spec["phases"]
    idx = int(g * len(phases) / N_GOP)
    idx = min(idx, len(phases) - 1)
    bps = phases[idx]["bps"]
    n = int(bps * GOP_MS / 8.0 / F.PACKET_WIRE)
    return max(5, min(24, n))


def build_branch(icodes, received_channels):
    branch = torch.zeros_like(icodes, dtype=torch.float32)
    if received_channels:
        ch = torch.as_tensor(sorted(set(received_channels)), dtype=torch.long)
        branch[:, :, ch, :, :] = C.dequant_neutral(icodes[:, :, ch, :, :], BITS)
    return branch


def decode_or_black(model, entry, common_raw, received_channels):
    """真解码；common 不可解返回 blackscreen（可解码性失败，不是画质指标）。"""
    if common_raw is None:
        return None, 0, []
    cq = F.to_cq(common_raw, entry["cq"][BITS])
    branch = build_branch(entry["icodes"][BITS], received_channels)
    out = C.decode_to_frames(model, cq, branch, entry["actual"])
    ps, ss = [], []
    for t in range(entry["actual"]):
        ref = entry["gop"][0, t]
        ps.append(C.psnr(out[t], ref))
        ss.append(C.ssim(out[t], ref))
    return out, entry["actual"], (ps, ss)


def run_one_gop(model, entry, order, arm, m, budget, loss_bits, gop_idx):
    """单 GOP：构造分片 -> 施加丢包 -> RS/XOR 恢复 -> 真解码。"""
    cq = entry["cq"][BITS]
    codes_c, _ = C.quantize_experimental(cq, BITS)
    common_bytes = pack(codes_c.numpy(), BITS)
    assert len(common_bytes) == 2880
    icodes = entry["icodes"][BITS]

    deadline_trim = (arm == "layered_nofec" and gop_idx == N_GOP - 1)
    seq = F.build_layout(common_bytes, icodes, order, m, budget, arm,
                         deadline_trim=deadline_trim)
    assert len(loss_bits) >= budget
    bits = np.asarray(loss_bits[:budget], dtype=np.uint8)
    received = [s for s, b in zip(seq, bits) if not b]
    lost = [s for s, b in zip(seq, bits) if b]

    raw, recovered, reason = F.common_recover(received, arm, m, budget)
    channels = []
    for s in received:
        if s["kind"] == "I":
            channels.extend(s["channels"])
    out, ndec, metrics = decode_or_black(model, entry, raw, channels)

    eff = sum(s["bytes_effective"] for s in seq)
    pad = sum(s["bytes_pad"] for s in seq)
    wire = budget * F.PACKET_WIRE
    return dict(
        arm=arm, m=m, budget=budget, wire=wire,
        bytes_effective=eff, bytes_pad=pad,
        bytes_common=2880, bytes_fec=(m * F.SHARD_BYTES if arm != "legacy_xor" else 1440),
        bytes_ind_effective=eff - 2880 - (m * F.SHARD_BYTES if arm != "legacy_xor" else 1440),
        header_bytes=budget * F.APP_HEADER, ip_udp_bytes=budget * F.IP_UDP,
        common_ok=raw is not None, recovered=recovered, reason=reason,
        physical_loss=int(bits.sum()), lost_kinds=[s["kind"] for s in lost],
        n_decoded=ndec, psnr=metrics[0] if metrics else None,
        ssim=metrics[1] if metrics else None,
        n_channels_received=len(set(channels)),
    )


def aggregate_arm(results):
    dec_frames = sum(r["n_decoded"] for r in results)
    total_frames = sum(4 for _ in results)
    ps = [v for r in results for v in (r["psnr"] or [])]
    ss = [v for r in results for v in (r["ssim"] or [])]
    events = dict(app_drop=0, not_observed=0, ctrl_unsent=0, physical_loss=0)
    for r in results:
        events["app_drop"] += r["bytes_pad"] // F.SHARD_BYTES
        events["not_observed"] += int(not r["common_ok"])
        # 因 FEC 保护而让出的增强片数（相对同预算无冗余臂）
        events["ctrl_unsent"] += (r["m"] if r["arm"] not in ("fixed_full", "layered_nofec")
                                  else 0)
        events["physical_loss"] += r["physical_loss"]
    return dict(
        sent_bytes=sum(r["wire"] for r in results),
        payload_effective=sum(r["bytes_effective"] for r in results),
        pad_bytes=sum(r["bytes_pad"] for r in results),
        bytes_fec=sum(r["bytes_fec"] for r in results),
        bytes_ind_effective=sum(r["bytes_ind_effective"] for r in results),
        decodable_frames=dec_frames, total_frames=total_frames,
        decodable_rate=round(dec_frames / max(total_frames, 1), 4),
        psnr_mean=round(float(np.mean(ps)), 4) if ps else None,
        ssim_mean=round(float(np.mean(ss)), 5) if ss else None,
        recovered_gops=sum(int(r["recovered"]) for r in results),
        undecodable_gops=sum(int(not r["common_ok"]) for r in results),
        events=events,
    )


def run_scenario(model, cache, vname, trace, spec, order_meta_fn):
    rng = np.random.default_rng(spec.get("seed", 20261210))
    # 第一个 stride 作为会话建立期的 RTCP 丢包探测窗口（带外反馈，不计入实发媒体字节），
    # 之后每个 stride 对应一个 GOP 的媒体包；所有臂共享同一探测窗口与同一丢包序列。
    n_bits = F.GE_STRIDE * (N_GOP + 1) + F.LOSS_TRACK_BUDGET + 32
    if spec["kind"] == "loss":
        loss_seq = sample_ge_loss(rng, n_bits, spec["pi_b"], spec["burst"])
    else:
        loss_seq = np.zeros(n_bits, dtype=np.uint8)

    budgets = [budget_packets(spec, g) for g in range(N_GOP)]
    arms = {}
    detail = []
    for arm in ARMS:
        # RTCP 探测窗口：会话建立期观测，不占媒体预算；自适应臂据此从第 0 个 GOP 即可切档。
        window = deque(maxlen=F.GE_STRIDE * 2)
        window.extend(loss_seq[:F.GE_STRIDE].tolist())
        per_gop = []
        for g in range(N_GOP):
            entry = cache[vname][g]
            ic = entry["icodes"][BITS]
            order, meta = order_meta_fn(vname, g, ic)
            budget = budgets[g]
            if arm == "adaptive_joint_rs":
                d = F.choose_m_adaptive(window, budget)
            elif arm == "fixed_bl_rs":
                d = F.choose_m_fixed(budget, fixed_m=2)
            elif arm == "legacy_xor":
                d = dict(m=1, m_raw=1, cap=1, p_hat=None, burst_hat=None)
            else:
                d = dict(m=0, m_raw=0, cap=0, p_hat=None, burst_hat=None)
            start = (g + 1) * F.GE_STRIDE
            bits = loss_seq[start: start + budget]
            r = run_one_gop(model, entry, order, arm, d["m"], budget, bits, g)
            r.update(gop=g, m_raw=d["m_raw"], p_hat=d["p_hat"],
                     burst_hat=d["burst_hat"], budget_packets=budget)
            per_gop.append(r)
            detail.append(dict(video=vname, trace=trace, **r))
            window.extend(bits.tolist())
        arms[arm] = aggregate_arm(per_gop)
        arms[arm]["m_history"] = [r["m"] for r in per_gop]
        arms[arm]["p_hat_history"] = [r["p_hat"] for r in per_gop]

    sends = [arms[a]["sent_bytes"] for a in ARMS]
    spread = (max(sends) - min(sends)) / max(max(sends), 1)
    assert spread < 1e-9, f"equal-wire violated: {spread}"
    return dict(video=vname, trace=trace, desc=spec["desc"],
                kind=spec["kind"], budgets_packets=budgets,
                arms=arms, equal_wire_spread=round(spread, 6)), detail


def build_order_fn(static_orders, ablation_order, order_name):
    def fn(vname, g, ic):
        return get_order(order_name, vname, g, ic, static_orders, ablation_order, group_count=8)
    return fn


def baseline_check(model, cache):
    """改编解码逻辑前的红线校验：A≈19.21 / C≈21.28 dB（reference）。"""
    e = cache["reference"][0]
    common_bytes = pack(C.quantize_experimental(e["cq"][BITS], BITS)[0].numpy(), BITS)
    cq = F.to_cq(common_bytes, e["cq"][BITS])
    full = torch.zeros_like(e["icodes"][BITS], dtype=torch.float32)
    full = C.dequant_neutral(e["icodes"][BITS], BITS)
    out = C.decode_to_frames(model, cq, full, e["actual"])
    a_ps = float(np.mean([C.psnr(out[t], e["gop"][0, t]) for t in range(e["actual"])]))
    # A 档：common 全 + individual 全零（中性）
    z = torch.zeros_like(e["icodes"][BITS], dtype=torch.float32)
    outa = C.decode_to_frames(model, cq, z, e["actual"])
    a_only = float(np.mean([C.psnr(outa[t], e["gop"][0, t]) for t in range(e["actual"])]))
    return dict(full_C_psnr=round(a_ps, 4), A_common_only_psnr=round(a_only, 4),
                expected_full_C=21.28, expected_A=19.21,
                pass_=abs(a_ps - 21.28) < 1.0 and abs(a_only - 19.21) < 1.0)


def no_loss_sweep(model, cache, order_fn):
    """无丢包等预算扫描：Adaptive(m=0) vs Fixed-BL+RS(m=2) 的冗余换画质。"""
    rows = []
    zero = np.zeros(F.LOSS_TRACK_BUDGET + 16, dtype=np.uint8)
    for vname in C.VIDEOS:
        for budget in (6, 7, 8, 9, 10):
            per_arm = {}
            for arm in ("fixed_bl_rs", "adaptive_joint_rs"):
                rs = []
                for g in range(N_GOP):
                    e = cache[vname][g]
                    order, _ = order_fn(vname, g, e["icodes"][BITS])
                    if arm == "adaptive_joint_rs":
                        d = F.choose_m_adaptive(deque(maxlen=48), budget)
                    else:
                        d = F.choose_m_fixed(budget, 2)
                    r = run_one_gop(model, e, order, arm, d["m"], budget,
                                    zero, g)
                    r["m"] = d["m"]
                    rs.append(r)
                agg = aggregate_arm(rs)
                per_arm[arm] = agg
            rows.append(dict(video=vname, budget_packets=budget,
                             payload_budget=budget * F.SHARD_BYTES,
                             wire_bytes=budget * F.PACKET_WIRE,
                             fixed_bl_rs=per_arm["fixed_bl_rs"],
                             adaptive_joint_rs=per_arm["adaptive_joint_rs"],
                             psnr_gain=round((per_arm["adaptive_joint_rs"]["psnr_mean"] or 0)
                                             - (per_arm["fixed_bl_rs"]["psnr_mean"] or 0), 4),
                             ssim_gain=round((per_arm["adaptive_joint_rs"]["ssim_mean"] or 0)
                                             - (per_arm["fixed_bl_rs"]["ssim_mean"] or 0), 5),
                             redundancy_bytes_saved=per_arm["fixed_bl_rs"]["bytes_fec"]
                                                    - per_arm["adaptive_joint_rs"]["bytes_fec"],
                             enhancement_bytes_gained=per_arm["adaptive_joint_rs"]["bytes_ind_effective"]
                                                      - per_arm["fixed_bl_rs"]["bytes_ind_effective"]))
    return rows


def summarize(results, sweep):
    def gsum(arm, key):
        return sum(r["arms"][arm][key] for r in results)

    recovered = {a: gsum(a, "recovered_gops") for a in ARMS}
    undec = {a: gsum(a, "undecodable_gops") for a in ARMS}
    old_xor_recovered = recovered["legacy_xor"]
    adaptive_recovered = recovered["adaptive_joint_rs"]
    holdout = [r for r in results if r["video"] in C.HOLDOUT]
    noloss = [r for r in results if r["kind"] == "bandwidth"]

    def psnr_compare(a, b, subset):
        vals = [(r["arms"][a]["psnr_mean"], r["arms"][b]["psnr_mean"]) for r in subset
                if r["arms"][a]["psnr_mean"] is not None and r["arms"][b]["psnr_mean"] is not None]
        if not vals:
            return dict(n=0)
        d = [x - y for x, y in vals]
        return dict(n=len(vals), mean_delta=round(float(np.mean(d)), 4),
                    wins=sum(1 for x in d if x > 1e-6),
                    losses=sum(1 for x in d if x < -1e-6),
                    ties=sum(1 for x in d if abs(x) <= 1e-6))

    return dict(
        key_findings=dict(
            adaptive_vs_old_xor_extra_recovered_gops=adaptive_recovered - old_xor_recovered,
            adaptive_vs_old_xor_recovered_detail=dict(
                adaptive_joint_rs=adaptive_recovered, legacy_xor=old_xor_recovered,
                fixed_bl_rs=recovered["fixed_bl_rs"]),
            adaptive_vs_old_xor_extra_recovered_holdout=(
                sum(r["arms"]["adaptive_joint_rs"]["recovered_gops"] for r in holdout)
                - sum(r["arms"]["legacy_xor"]["recovered_gops"] for r in holdout)),
            no_loss_savings_vs_fixed_bl_rs=dict(
                bandwidth_scenarios=psnr_compare("adaptive_joint_rs", "fixed_bl_rs", noloss),
                sweep_psnr_gain_mean=round(float(np.mean([r["psnr_gain"] for r in sweep])), 4),
                sweep_ssim_gain_mean=round(float(np.mean([r["ssim_gain"] for r in sweep])), 5),
                sweep_redundancy_bytes_saved_mean=round(float(np.mean(
                    [r["redundancy_bytes_saved"] for r in sweep])), 1),
                sweep_enhancement_bytes_gained_mean=round(float(np.mean(
                    [r["enhancement_bytes_gained"] for r in sweep])), 1)),
            holdout_win_loss=dict(
                adaptive_vs_fixed_full=psnr_compare("adaptive_joint_rs", "fixed_full", holdout),
                adaptive_vs_legacy_xor=psnr_compare("adaptive_joint_rs", "legacy_xor", holdout),
            ),
        ),
        totals=dict(n_scenarios=len(results), n_gops=len(results) * N_GOP,
                    recovered_gops_by_arm=recovered,
                    undecodable_gops_by_arm=undec,
                    decodable_rate_by_arm={a: round(gsum(a, "decodable_frames") /
                                                    max(gsum(a, "total_frames"), 1), 4) for a in ARMS}),
    )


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

    from phase1_layering import build_ablation_gain_order
    cfg_path = C.BASE / "reports/best_layering_config.json"
    order_name = C.load_json(cfg_path).get("best_order", "per_gop_energy") if cfg_path.exists() else "per_gop_energy"
    energy = {v: [channel_energy(cache[v][g]["icodes"][BITS]) for g in range(N_GOP)] for v in C.VIDEOS}
    static = {"static_global_energy": build_global_static_order(C.TRAINSET, energy, "static_global_energy")}
    ablation = None
    if order_name == "static_ablation_gain":
        ap_path = HERE / "ablation_order.json"
        if ap_path.exists():
            ablation = C.load_json(ap_path)
        else:
            ablation = build_ablation_gain_order(model, "reference", cache, BITS)
            C.dump_json(ap_path, ablation)
    order_fn = build_order_fn(static, ablation, order_name)
    print(f"[S3] order={order_name} smoke={args.smoke}", flush=True)

    base = baseline_check(model, cache)
    print(f"[S3] baseline {base}", flush=True)
    if not base["pass_"]:
        raise RuntimeError("baseline A/C PSNR gate failed; refuse to proceed")

    if args.smoke:
        spec = build_trace_library()["ge_pi10_b4"]
        entry = cache["reference"][0]
        rng = np.random.default_rng(spec["seed"])
        probe = sample_ge_loss(rng, F.GE_STRIDE, spec["pi_b"], spec["burst"])
        bits = sample_ge_loss(rng, F.LOSS_TRACK_BUDGET, spec["pi_b"], spec["burst"])
        budget = F.LOSS_TRACK_BUDGET
        out = {}
        for arm in ARMS:
            window = deque(maxlen=F.GE_STRIDE * 2)
            window.extend(probe.tolist())
            if arm == "adaptive_joint_rs":
                d = F.choose_m_adaptive(window, budget)
            elif arm == "fixed_bl_rs":
                d = F.choose_m_fixed(F.LOSS_TRACK_BUDGET, 2)
            else:
                d = dict(m=1 if arm == "legacy_xor" else 0, m_raw=0, p_hat=None, burst_hat=None)
            r = run_one_gop(model, entry, order_fn("reference", 0, entry["icodes"][BITS])[0],
                            arm, d["m"], F.LOSS_TRACK_BUDGET, bits, 0)
            out[arm] = dict(common_ok=r["common_ok"], recovered=r["recovered"],
                            reason=r["reason"], n_decoded=r["n_decoded"],
                            psnr=r["psnr"] and round(float(np.mean(r["psnr"])), 4),
                            n_packets=budget, m=d["m"], p_hat=d["p_hat"], burst_hat=d["burst_hat"])
        result = dict(mode="smoke", gops=1, baseline=base, arms=out,
                      probe_loss_bits=probe.tolist(), loss_bits=bits.tolist(),
                      elapsed_s=round(time.time() - t0, 2))
        (HERE / "smoke_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("[S3] smoke done:", json.dumps(out, ensure_ascii=False), flush=True)
        return result

    lib = build_trace_library()
    results, details = [], []
    for vi, vname in enumerate(C.VIDEOS):
        for ti, (trace, spec) in enumerate(lib.items()):
            r, d = run_scenario(model, cache, vname, trace, spec, order_fn)
            results.append(r)
            details.extend(d)
            print(f"[S3] {vi+1}/4 {vname:11} {ti+1:2}/12 {trace:26} "
                  f"adaptive dec={r['arms']['adaptive_joint_rs']['decodable_rate']:.3f} "
                  f"xor dec={r['arms']['legacy_xor']['decodable_rate']:.3f} "
                  f"spread={r['equal_wire_spread']}", flush=True)
            if (vi * 12 + ti + 1) % 12 == 0:
                PARTIAL.write_text(json.dumps(dict(n=len(results), elapsed_s=round(time.time() - t0, 1)),
                                              ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                with open(EVENTS, "w", encoding="utf-8") as f:
                    for e in details:
                        f.write(json.dumps(e, ensure_ascii=False) + "\n")

    with open(EVENTS, "w", encoding="utf-8") as f:
        for e in details:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    sweep = no_loss_sweep(model, cache, order_fn)
    summary = summarize(results, sweep)
    report = dict(
        experiment="sub3_fec_adapt_RS_UEP_interleave_adaptive",
        status="OFFLINE_SIMULATED_NETWORK_modelA_true_decode",
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        model="Model A (PING_LAN_TRAINED_20261201, 3bit MoE, common+individual)",
        model_b_mixing="NONE",
        baseline=base,
        rs=dict(k=R.K_DATA, shard_bytes=R.SHARD_BYTES, common_bytes=R.COMMON_BYTES,
                backend=R.get_backend(), available_backends=R.available_backends(),
                m_values=[0, 1, 2, 3, 4],
                unit_test="rs_unit_test.json",
                guarantee="any loss of <=m shares among 4+m is bit-exact recovered (exhaustively tested)"),
        byte_accounting=dict(
            effective_payload="3bit 量化码打包字节 + RS parity 字节（承载信息）",
            pad="零填充分片（维持等实发字节，不承载信息、不改善画质）",
            wire="720B/片 payload+pad + 40B 应用头 + 28B IP/UDP = 788B/片",
            per_packet_payload_bytes=F.SHARD_BYTES, per_packet_wire_bytes=F.PACKET_WIRE,
            note="所有分配比值分别给出 payload 口径与 wire 口径；pad 单列，不计入有效载荷"),
        arms=dict(
            fixed_full="m=0 无冗余，剩余字节全给增强层（per-GOP 能量序）",
            layered_nofec="m=0，末 GOP 主动放弃最低优先级增强片（转 pad，等字节）",
            fixed_bl_rs="固定 RS(4,6) m=2 保护 common，跨包交织，余量给增强",
            adaptive_joint_rs="滑窗 p_loss/突发长度动态 m∈{0..4}，跨包交织，严格等字节",
            legacy_xor="对照旧双块 XOR：common 连续两块 + 1 XOR 校验（连丢跨块 2 包失效）"),
        event_columns=dict(app_drop="pad 分片数（信息被应用主动丢弃/零填充）",
                           not_observed="common 不可解导致黑屏的 GOP 数",
                           ctrl_unsent="相对基准预算未发出的增强片数",
                           physical_loss="GE 物理丢包数"),
        evidence=dict(
            decodability_only="救回黑屏仅记为可解码性恢复，严禁称画质提升",
            lpips="NA (environment missing)",
            seed="仅用于 GE 网络丢包轨迹；四臂共用同一 seed 与同一丢包序列",
            determinism="模型确定性推理，无多 seed 伪造",
            videos="4 独立视频；check.mp4 已剔除（与 reference 同 SHA256）"),
        equal_wire=dict(max_spread=max(r["equal_wire_spread"] for r in results),
                        target=0.000),
        summary=summary,
        no_loss_sweep=sweep,
        results=results,
        elapsed_s=round(time.time() - t0, 1),
    )
    C.dump_json(OUT, report)
    print(f"[S3] DONE {len(results)} scenarios in {report['elapsed_s']}s -> {OUT}", flush=True)
    print(json.dumps(summary["key_findings"], ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
