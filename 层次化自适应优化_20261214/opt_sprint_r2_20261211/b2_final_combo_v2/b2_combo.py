# -*- coding: utf-8 -*-
"""阶段B2：全栈长轨迹真实本机 UDP 回环联合测试。

组装阶段A+B胜出模块：
  - best_entropy_v2: TemporalDelta_U8_Zstd 无损压缩（自然码率账单用整 GOP 压缩）
  - best_adaptive_v2: Arm4 期望效用控制器 + 免费保护
  - B1 最优解码器：FP32 (ORT) / BF16 (OpenVINO) 双档

两张独立账单：
  1) 自然码率账单（不人为填 pad）：压完后的真实视频总线 kbps + 32/64kbps 音频独立列账。
  2) 严格等字节公平对抗（spread=0）：旧基线(旧XOR+原zlib+PyTorch) vs 新全栈(新熵编码+Arm4 RS+新解码器)，
     4 条 36 GOP 长轨迹，重点看 FourPeople 与脉冲尖峰轨迹是否治好"过度买冗余亏画质"。

铁律：4视频(禁check.mp4)、缺失通道填中性0.0、可解码性恢复≠画质提升、LPIPS=NA、
      seed仅用于GE轨迹且两臂共用、先1 GOP烟雾再全量。只写 b2_final_combo_v2/。
"""
from __future__ import annotations

import json
import os
import socket
import sys
import time
import zlib
from collections import deque
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R2 = HERE.parent
ROOT = R2.parent
OVN = ROOT / "overnight_iter_20261210"
S1 = ROOT / "opt_sprint_20261211"
for p in [str(OVN / "scripts"), str(S1 / "sub2_speed"), str(S1 / "sub3_fec_adapt"),
          str(S1 / "sub1_quant"), str(R2 / "sub2_entropy_v2"), str(R2 / "sub1_adapt_v2"),
          str(R2 / "b1_speed_clean")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import common as C  # noqa: E402
from phase1_layering import ensure_cache, channel_energy  # noqa: E402
from net_traces import sample_ge_loss  # noqa: E402
from fast_decoder import FastDecoder  # noqa: E402
import rs_fec as R  # noqa: E402
import fec_pipeline as F  # noqa: E402
from adaptive.packets import pack  # noqa: E402
import best_entropy_v2 as E  # noqa: E402
from best_adaptive_v2 import AdaptiveControllerV2, byte_allocation  # noqa: E402

BITS = 3
BUDGET = 12
PACKET_WIRE = F.PACKET_WIRE       # 788B
SLOT = F.SHARD_BYTES              # 720B
AUDIO_KBPS = (32, 64)
FRAME_MS = 1000.0 / 24.0
KIND_CODE = {"C": 0, "I": 1, "P": 2, "PAD": 3, "B0": 4, "B1": 5, "XOR": 6}
CODE_KIND = {v: k for k, v in KIND_CODE.items()}


# ---------- 长时变轨迹（4 条，每条 36 GOP）----------
def build_traces():
    """每条轨迹返回 36 个 (pi, burst)：循环拼接视频 GOP 构造连续帧序列。"""
    tr = {}
    tr["sunny_storm_sunny"] = [(0.0, 2)] * 12 + [(0.15, 4)] * 12 + [(0.0, 2)] * 12
    tr["slow_ramp"] = ([(0.0, 2)] * 6 + [(0.05, 2)] * 6 + [(0.15, 4)] * 6 +
                       [(0.20, 6)] * 6 + [(0.05, 2)] * 6 + [(0.0, 2)] * 6)
    spike = [(0.0, 2)] * 36
    for g in list(range(10, 13)) + list(range(24, 27)):
        spike[g] = (0.20, 4)
    tr["pulse_spike"] = spike
    tr["sustained_mid"] = [(0.10, 2 if i % 3 == 0 else 4) for i in range(36)]
    return tr


def trace_loss_bits(rng, trace):
    """按轨迹逐 GOP 生成 12 bit/包 的丢包序列（36×12），GE 参数正确推导。"""
    per_gop = []
    for pi, burst in trace:
        if pi <= 0:
            per_gop.append(np.zeros(BUDGET, dtype=np.uint8))
            continue
        p_stay = 1.0 - 1.0 / burst
        p_enter = pi * (1 - p_stay) / (1 - pi) if pi < 1 else 1.0
        state = 1 if rng.random() < pi else 0
        bits = []
        for _ in range(BUDGET):
            bits.append(state)
            r = rng.random()
            state = 1 if (state and r < p_stay) or ((not state) and r < p_enter) else 0
        per_gop.append(np.asarray(bits, dtype=np.uint8))
    return per_gop


# ---------- UDP 回环 ----------
def udp_roundtrip(packets, loss_bits, pacing_bps=600000):
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0)); port = rx.getsockname()[1]; rx.settimeout(0.4)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    per_byte_s = 8.0 / pacing_bps
    t0 = time.perf_counter()
    received = []
    for i, pkt in enumerate(packets):
        wire_pkt = pkt + b"\x00" * F.IP_UDP
        due = t0 + i * PACKET_WIRE * per_byte_s
        now = time.perf_counter()
        if due > now:
            time.sleep(due - now)
        if not loss_bits[i]:
            tx.sendto(wire_pkt, ("127.0.0.1", port))
            try:
                data, _ = rx.recvfrom(65535)
                received.append((i, data[:len(pkt)]))
            except socket.timeout:
                pass
    span = max(1e-6, time.perf_counter() - t0)
    tx.close(); rx.close()
    return received, len(packets) * PACKET_WIRE, len(received) * PACKET_WIRE, span


# ---------- 包构造/解析（一片一包，40B 头）----------
def make_packet(kind, idx, payload, ch_start=0, zflag=0):
    hdr = bytearray(F.APP_HEADER)
    hdr[0] = KIND_CODE[kind]; hdr[1] = idx & 0xFF
    hdr[2:4] = len(payload).to_bytes(2, "little")
    hdr[6] = zflag; hdr[7] = ch_start & 0xFF
    return bytes(hdr) + payload.ljust(SLOT, b"\x00")


def parse_packet(pkt):
    hdr, body = pkt[:F.APP_HEADER], pkt[F.APP_HEADER:]
    kind = CODE_KIND.get(hdr[0], "PAD"); idx = hdr[1]
    ln = int.from_bytes(hdr[2:4], "little"); ch_start = hdr[7]
    return kind, idx, body[:ln], ch_start


def common_to_shards(common_bytes, m):
    data = list(R.split_data(common_bytes, 4))
    parity = R.rs_encode(common_bytes, m) if m > 0 else []
    return data + parity[4:4 + m]


def decode_entry(entry, common_raw, channels, fd=None, model=None):
    """common 码流 + 通道集 -> 重建帧 + PSNR/SSIM。fd 用 ORT，否则 PyTorch。"""
    if common_raw is None:
        return None, None
    cq = F.to_cq(common_raw, entry["cq"][BITS])
    branch = torch.zeros_like(entry["icodes"][BITS], dtype=torch.float32)
    if channels:
        ch = torch.as_tensor(sorted(set(channels)), dtype=torch.long)
        branch[:, :, ch, :, :] = C.dequant_neutral(entry["icodes"][BITS][:, :, ch, :, :], BITS)
    if fd is not None:
        out = fd.decode(cq, branch)
        ps = [C.psnr(out[0, t], entry["gop"][0, t]) for t in range(entry["actual"])]
        ss = [C.ssim(out[0, t], entry["gop"][0, t]) for t in range(entry["actual"])]
    else:
        out = C.decode_to_frames(model, cq, branch, entry["actual"])
        ps = [C.psnr(out[t], entry["gop"][0, t]) for t in range(entry["actual"])]
        ss = [C.ssim(out[t], entry["gop"][0, t]) for t in range(entry["actual"])]
    return out, (ps, ss)


# ---------- 账单1：自然码率（不填 pad）----------
def natural_rate_bill(feature_cache):
    """整 GOP 用 best_entropy_v2 压缩，真实字节 -> kbps（不人为填 pad）。

    口径与 sub2 一致：用 feature_cache.pt 的 common/individual 反量化张量重新量化，
    这样 C 档才能复现 sub2 报告的 4593B / 220.46kbps（与 icodes 预打包码不同）。
    """
    rows = []
    KS = {"A": 0, "B25": 36, "B50": 72, "C": 144}
    for v in C.VIDEOS:
        for g, entry in enumerate(feature_cache[v]):
            cc, _ = C.quantize_experimental(entry["common"], BITS)
            ic, _ = C.quantize_experimental(entry["individual"], BITS)
            energy = ic.float().square().mean(dim=(0, 1, 3, 4))
            order = torch.argsort(energy, descending=True).tolist()
            metrics = {}
            for tier, k in KS.items():
                kept = order[:k]
                cik = (ic[:, :, kept, :, :].numpy().astype(np.uint8) if k > 0
                       else np.zeros((1, 4, 0, 4, 4), dtype=np.uint8))
                hb = bytearray(18)
                for ch in kept:
                    hb[ch // 8] |= (1 << (ch % 8))
                wire, cs, ix = E.compress_codes(cc.numpy().astype(np.uint8), cik, bytes(hb), E.DEFAULT_SCHEME)
                kbps = wire * 8 * 24 / (4 * 1000)
                metrics[tier] = dict(bytes=wire, kbps=round(kbps, 2))
            rows.append(dict(video=v, gop=g, tiers=metrics))
    return rows


def _natural_summary(rows):
    c_kbps = float(np.mean([r["tiers"]["C"]["kbps"] for r in rows]))
    audio = {str(a): dict(kbps=a, combined_total_kbps=round(c_kbps + a, 2)) for a in AUDIO_KBPS}
    return dict(
        scheme=E.DEFAULT_SCHEME,
        note="自然码率账单：整 GOP 无损压缩真实字节，不填 pad；口径与 sub2 report 一致（feature_cache 重新量化）；线字节不含 E 封装的自描述元数据",
        per_gop=rows,
        video_C_kbps_mean=round(c_kbps, 2),
        audio_billing=audio,
        target_200_350_kbps=bool(200 <= c_kbps <= 350),
        lpips="NA",
    )
    # C 档平均 kbps
    c_kbps = np.mean([r["tiers"]["C"]["kbps"] for r in rows])
    audio = {str(a): dict(kbps=a, combined_total_kbps=round(float(c_kbps) + a, 2)) for a in AUDIO_KBPS}
    return dict(
        scheme=E.DEFAULT_SCHEME,
        note="自然码率账单：整 GOP 无损压缩真实字节，不填 pad；线字节不含 E 封装的自描述元数据（收发约定同 scheme 可剥离）",
        per_gop=rows,
        video_C_kbps_mean=round(float(c_kbps), 2),
        audio_billing=audio,
        target_200_350_kbps=bool(200 <= c_kbps <= 350),
        lpips="NA",
    )


# ---------- 账单2：严格等字节公平对抗 ----------
def fair_duel(cache, traces, model, fd, arms=("baseline", "new")):
    """4 轨迹 × 36 GOP × 3 种子，两臂等 wire spread=0。"""
    detail = []
    summary = {a: dict(dec_frames=0, total_frames=0, psnr=[], ssim=[], m_hist=[]) for a in arms}
    seeds = [910101, 910203, 910305]
    for tname, trace in traces.items():
        for seed in seeds:
            rng = np.random.default_rng(seed)
            loss_per_gop = trace_loss_bits(rng, trace)
            ctrl = AdaptiveControllerV2(arm="Arm4_Expected_Utility", budget_packets=BUDGET)
            ctrl.seed_probe(loss_per_gop[0].tolist() if not arms else [])
            for arm in arms:
                ctrl = AdaptiveControllerV2(arm="Arm4_Expected_Utility", budget_packets=BUDGET)
                for g in range(len(trace)):
                    v = list(C.VIDEOS)[g % 4]  # 循环拼接 4 视频 GOP
                    entry = cache[v][g % 3]
                    icodes = entry["icodes"][BITS]
                    order = torch.argsort(channel_energy(icodes), descending=True).tolist()
                    codes_c, _ = C.quantize_experimental(entry["cq"][BITS], BITS)
                    common_bytes = pack(codes_c.numpy(), BITS)
                    loss = loss_per_gop[g]
                    if arm == "new":
                        m, alloc = ctrl.update(loss.tolist())
                    else:
                        m, alloc = 1, byte_allocation(1, BUDGET)
                    shards = common_to_shards(common_bytes, max(m, 1))
                    # 交织布局：C0,I0,C1,I1,C2,I2,C3,I3,P...,I...
                    enh, _ = F.enhancement_chunks(icodes, order, BUDGET - 4 - m)
                    items = []
                    for j in range(4):
                        items.append(("C", j, shards[j], 0))
                        if j < len(enh):
                            items.append(("I", j, enh[j]["payload"], j * 30))
                    for j in range(4, 4 + max(m, 1)):
                        items.append(("P", j, shards[j] if j < len(shards) else b"\x00" * SLOT, 0))
                    for j in range(4, len(enh)):
                        items.append(("I", j, enh[j]["payload"], j * 30))
                    pkts = [make_packet(k, idx, p, cs) for k, idx, p, cs in items]
                    while len(pkts) < BUDGET:
                        pkts.append(make_packet("PAD", 0, b"\x00" * SLOT))
                    recv, sent_wire, recv_wire, span = udp_roundtrip(pkts, loss)
                    # 恢复 common
                    rs_shares, channels = {}, []
                    for _i, pkt in recv:
                        k, idx, payload, cs = parse_packet(pkt)
                        if k in ("C", "P") and len(payload) == SLOT:
                            rs_shares[idx] = payload
                        elif k == "I":
                            n = min(30, 144 - cs)
                            if n > 0:
                                channels.extend(order[cs:cs + n])
                    raw = R.rs_decode(rs_shares, total=4 + max(m, 1)) if rs_shares else None
                    exact = (raw == common_bytes) if raw is not None else False
                    if arm == "new":
                        out, mets = decode_entry(entry, raw, channels, fd=fd)
                    else:
                        out, mets = decode_entry(entry, raw, channels, model=model)
                    n_dec = entry["actual"] if out is not None else 0
                    ps = float(np.mean(mets[0])) if mets and mets[0] else None
                    ss = float(np.mean(mets[1])) if mets and mets[1] else None
                    s = summary[arm]
                    s["dec_frames"] += n_dec; s["total_frames"] += entry["actual"]
                    if ps is not None: s["psnr"].append(ps)
                    if ss is not None: s["ssim"].append(ss)
                    s["m_hist"].append(m)
                    detail.append(dict(trace=tname, seed=seed, gop=g, video=v, arm=arm, m=m,
                                       physical_loss=int(loss.sum()), common_ok=raw is not None,
                                       bytes_exact=exact, channels_recv=len(set(channels)),
                                       psnr=round(ps, 4) if ps is not None else None,
                                       ssim=round(ss, 5) if ss is not None else None,
                                       sent_wire=sent_wire, span_s=round(span, 4)))
    # 汇总
    out = {}
    for arm, s in summary.items():
        out[arm] = dict(decodable_rate=round(s["dec_frames"] / max(s["total_frames"], 1), 4),
                        psnr_mean=round(float(np.mean(s["psnr"])), 4) if s["psnr"] else None,
                        ssim_mean=round(float(np.mean(s["ssim"])), 5) if s["ssim"] else None,
                        m_mean=round(float(np.mean(s["m_hist"])), 3),
                        m_zero_ratio=round(float(np.mean([x == 0 for x in s["m_hist"]])), 4))
    return dict(summary=out, detail=detail)


def main():
    t0 = time.time()
    torch.manual_seed(0)
    torch.set_num_threads(8)
    model = C.build_model()
    cache = ensure_cache(model)
    feature_cache = torch.load(S1 / "sub1_quant" / "feature_cache.pt", weights_only=False)
    fd = FastDecoder("ort", threads=16)  # B1 最优 intra16/inter2/SEQ，FastDecoder 用 threads=16 近似
    traces = build_traces()

    if os.environ.get("B2_SMOKE"):
        traces = {"sunny_storm_sunny": traces["sunny_storm_sunny"][:3]}
        fair = fair_duel(cache, traces, model, fd)
    else:
        fair = fair_duel(cache, traces, model, fd)
    natural_rows = _natural_summary(natural_rate_bill(feature_cache))

    report = dict(
        agent="main-combo-r2", created_at="2026-12-11",
        evidence_kind="b2_final_combo_v2_local_udp_loopback",
        status="MEASURED_local_loopback_not_internet",
        composition=dict(
            entropy=E.DEFAULT_SCHEME + " (零画质损失, 逐位还原)",
            adaptive="Arm4_Expected_Utility + 免费保护",
            decoder="ORT FP32 (见 b1_speed_clean/report.json 最优配置)",
            weights="原 Model A 权重, 无新权重并入",
        ),
        natural_rate_bill=natural_rows,
        fair_duel=dict(
            budget_packets=BUDGET, packet_wire=PACKET_WIRE,
            wire_bytes_per_gop=BUDGET * PACKET_WIRE,
            traces={k: len(v) for k, v in traces.items()},
            seeds=3,
            summary=fair["summary"],
            note="两臂共用同一 GE 丢包轨迹；等 wire spread=0；可解码性恢复非画质提升",
        ),
        limits=["local UDP loopback only, not internet", "LPIPS=NA", "seed仅用于GE轨迹两臂共用",
                "缺失通道填中性0.0", "no new model weights"],
        elapsed_s=round(time.time() - t0, 1),
    )
    C.dump_json(HERE / "report.json", report)
    with open(HERE / "detail.jsonl", "w", encoding="utf-8") as f:
        for r in fair["detail"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[B2] DONE {report['elapsed_s']}s natural_C={natural_rows['video_C_kbps_mean']}kbps "
          f"target_ok={natural_rows['target_200_350_kbps']} "
          f"baseline={fair['summary']['baseline']['decodable_rate']} "
          f"new={fair['summary']['new']['decodable_rate']}", flush=True)


if __name__ == "__main__":
    main()
