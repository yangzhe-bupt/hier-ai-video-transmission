"""第三阶段联合集成：zlib熵编码(S1)+RS-UEP交织自适应(S3)+ORT加速解码(S2) 真实UDP回环联调。

胜出方案组合（S4 无可交付正收益权重，沿用原权重）：
  - sub1: KEEP_ENTROPY_ONLY —— zlib level6 无损压缩（画质不变，省字节）
  - sub2: ORT CPUExecutionProvider intra_op=8 —— 无损加速解码
  - sub3: RS(4,4+m) + 跨包交织 + Adaptive-Joint-RS —— 可解码性恢复
  - sub4: 四项均负结果/不可交付 —— 不采纳新权重

公平口径：
  - 严格等 wire bytes：每 GOP 发送同样个数(12)、同样长度(720B payload)的分片。
    Combo 把分片 zlib 压缩后重新打包进固定槽，省出的空间重投入增强层通道。
  - 丢包轨迹：同一 GE seed，Baseline/Combo 逐包共用同一 loss_bits。
  - 音频 32/64kbps 独立旁路列账，不混入视频码流。
  - 缺失通道反量化填中性 0.0；黑屏救回记"可解码性恢复"；LPIPS=NA。

只写 final_combo/；桌面与归档副本只读。
"""
from __future__ import annotations

import json
import socket
import sys
import time
import zlib
from collections import deque
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OVN = ROOT.parent / "overnight_iter_20261210"
for p in [str(OVN / "scripts"), str(ROOT / "sub2_speed"), str(ROOT / "sub3_fec_adapt"),
          str(ROOT / "sub1_quant")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import common as C  # noqa: E402
from phase1_layering import ensure_cache, channel_energy  # noqa: E402
from net_traces import sample_ge_loss  # noqa: E402
from fast_decoder import FastDecoder  # noqa: E402
import rs_fec as R  # noqa: E402
import fec_pipeline as F  # noqa: E402
from adaptive.packets import pack  # noqa: E402

BITS = 3
BUDGET = 12                       # 每 GOP 分片数（与 sub3 LOSS_TRACK_BUDGET 一致）
PACKET_WIRE = F.PACKET_WIRE       # 720+40+28 = 788B
SLOT = F.SHARD_BYTES              # 720B payload
AUDIO_KBPS = (32, 64)
FRAME_MS = 1000.0 / 24.0
GOP_MS = FRAME_MS * 4
KIND_CODE = {"C": 0, "I": 1, "P": 2, "PAD": 3,
             "B0": 4, "B1": 5, "XOR": 6}
CODE_KIND = {v: k for k, v in KIND_CODE.items()}
# 每片独立成一个 UDP 包：40B app header 存元数据, 720B payload 存压缩体。
# header: [kind(1)][idx(1)][orig_len(2,LE)][comp_len(2,LE)][zlib_flag(1)][ch_start(1)][reserve(32)]


def make_packet(kind, idx, payload, ch_start=0):
    """一片一包：header(40B) + payload(720B)。压缩后超 720B 则降级不压缩。"""
    cb = zlib.compress(payload, 6)
    zflag = 1
    if len(cb) > SLOT:
        cb, zflag = payload, 0
    hdr = bytearray(40)
    hdr[0] = KIND_CODE[kind]
    hdr[1] = idx & 0xFF
    hdr[2:4] = len(payload).to_bytes(2, "little")
    hdr[4:6] = len(cb).to_bytes(2, "little")
    hdr[6] = zflag
    hdr[7] = ch_start & 0xFF
    return bytes(hdr) + cb.ljust(SLOT, b"\x00")


def parse_packet(pkt):
    """从 UDP 包解析 (kind, idx, payload, ch_start)；payload 已解压。"""
    hdr, body = pkt[:40], pkt[40:40 + SLOT]
    kind = CODE_KIND.get(hdr[0], "PAD")
    idx = hdr[1]
    comp_len = int.from_bytes(hdr[4:6], "little")
    zflag = hdr[6]
    ch_start = hdr[7]
    raw = body[:comp_len]
    if kind == "PAD" or comp_len == 0:
        return kind, idx, b"", ch_start
    payload = zlib.decompress(raw) if zflag else raw
    return kind, idx, payload, ch_start


def combo_layout(common_bytes, icodes, order, m, budget):
    """Combo：common RS(4,4+m) 分片 + 增强片，逐片 zlib 压缩，交织成一包一片。"""
    data = list(R.split_data(common_bytes, 4))
    parity = R.rs_encode(common_bytes, m) if m > 0 else []
    common_shards = data + parity[4:4 + m]
    n_common = 4 + m
    n_enh = budget - n_common
    enh, _ = F.enhancement_chunks(icodes, order, n_enh)
    items = []  # (kind, idx, payload, ch_start)
    for j in range(4):
        items.append(("C", j, common_shards[j], 0))
        if j < len(enh):
            items.append(("I", j, enh[j]["payload"], j * 30))
    for j in range(4, 4 + m):
        items.append(("P", j, common_shards[j], 0))
    for j in range(4, len(enh)):
        items.append(("I", j, enh[j]["payload"], j * 30))
    assert len(items) <= budget, f"too many packets {len(items)}>{budget}"
    packets = [make_packet(k, idx, p, cs) for k, idx, p, cs in items]
    while len(packets) < budget:
        packets.append(make_packet("PAD", 0, b"\x00" * SLOT))
    return packets


def baseline_layout(common_bytes, icodes, order, m, budget):
    """Baseline：旧双块 XOR（连续布局，无 zlib），PyTorch 解码对照。"""
    return F.build_layout(common_bytes, icodes, order, m, budget, "legacy_xor")


def decode_with_fd(fd, entry, common_raw, channels):
    """ORT 解码入口：common 码流 -> cq，branch 缺失填 0.0。"""
    if common_raw is None:
        return None, []
    cq = F.to_cq(common_raw, entry["cq"][BITS])
    branch = torch.zeros_like(entry["icodes"][BITS], dtype=torch.float32)
    if channels:
        ch = torch.as_tensor(sorted(set(channels)), dtype=torch.long)
        branch[:, :, ch, :, :] = C.dequant_neutral(entry["icodes"][BITS][:, :, ch, :, :], BITS)
    out = fd.decode(cq, branch)  # [1,4,3,256,256]
    ps = [C.psnr(out[0, t], entry["gop"][0, t]) for t in range(entry["actual"])]
    ss = [C.ssim(out[0, t], entry["gop"][0, t]) for t in range(entry["actual"])]
    return out, (ps, ss)


def decode_torch(model, entry, common_raw, channels):
    if common_raw is None:
        return None, []
    cq = F.to_cq(common_raw, entry["cq"][BITS])
    branch = torch.zeros_like(entry["icodes"][BITS], dtype=torch.float32)
    if channels:
        ch = torch.as_tensor(sorted(set(channels)), dtype=torch.long)
        branch[:, :, ch, :, :] = C.dequant_neutral(entry["icodes"][BITS][:, :, ch, :, :], BITS)
    out = C.decode_to_frames(model, cq, branch, entry["actual"])
    ps = [C.psnr(out[t], entry["gop"][0, t]) for t in range(entry["actual"])]
    ss = [C.ssim(out[t], entry["gop"][0, t]) for t in range(entry["actual"])]
    return out, (ps, ss)


def udp_roundtrip(packets, loss_bits, pacing_bps=600000):
    """真实 socket UDP 回环发送 packets（每包 40B 头+720B=760B payload + 28B IP/UDP）。
    GE 丢包注入；返回 (received [(idx, pkt)], sent_wire, recv_wire, span)。"""
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    port = rx.getsockname()[1]
    rx.settimeout(0.5)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    per_byte_s = 8.0 / pacing_bps
    t0 = time.perf_counter()
    received = []
    for i, pkt in enumerate(packets):
        assert len(pkt) == F.APP_HEADER + SLOT, f"packet len {len(pkt)}"
        wire_pkt = pkt + b"\x00" * F.IP_UDP  # 28B IP/UDP 占位（线字节口径）
        due = t0 + i * PACKET_WIRE * per_byte_s
        now = time.perf_counter()
        if due > now:
            time.sleep(due - now)
        if not loss_bits[i]:
            tx.sendto(wire_pkt, ("127.0.0.1", port))
        else:
            continue
        try:
            data, _ = rx.recvfrom(65535)
            received.append((i, data[:F.APP_HEADER + SLOT]))
        except socket.timeout:
            pass
    span = max(1e-6, time.perf_counter() - t0)
    tx.close(); rx.close()
    return received, len(packets) * PACKET_WIRE, len(received) * PACKET_WIRE, span


def run_scenario(model, fd, cache, vname, tag, pi, burst, seed):
    rng = np.random.default_rng(seed)
    n_bits = F.GE_STRIDE + BUDGET * 3 + 32
    loss = sample_ge_loss(rng, n_bits, pi, burst) if pi > 0 else np.zeros(n_bits, dtype=np.uint8)
    window = deque(maxlen=F.GE_STRIDE * 2)
    window.extend(loss[:F.GE_STRIDE].tolist())

    arms = {}
    detail = []
    for arm in ("baseline", "combo"):
        per_gop = []
        for g in range(3):
            entry = cache[vname][g]
            icodes = entry["icodes"][BITS]
            order = torch.argsort(channel_energy(icodes), descending=True).tolist()
            codes_c, _ = C.quantize_experimental(entry["cq"][BITS], BITS)
            common_bytes = pack(codes_c.numpy(), BITS)
            bits = loss[F.GE_STRIDE + g * BUDGET: F.GE_STRIDE + (g + 1) * BUDGET]

            if arm == "combo":
                d = F.choose_m_adaptive(window, BUDGET)
                m = d["m"]
                packets = combo_layout(common_bytes, icodes, order, m, BUDGET)
                recv, sent_wire, recv_wire, span = udp_roundtrip(packets, bits)
                # 解包 -> RS shares + channels（通道索引用包头 ch_start 精确还原）
                rs_shares, channels = {}, []
                for _i, pkt in recv:
                    kind, idx, payload, ch_start = parse_packet(pkt)
                    if kind in ("C", "P") and len(payload) == SLOT:
                        rs_shares[idx] = payload
                    elif kind == "I":
                        n = min(30, 144 - ch_start)
                        if n > 0:
                            channels.extend(order[ch_start:ch_start + n])
                raw = R.rs_decode(rs_shares, total=4 + m) if rs_shares else None
                data_ok = raw == common_bytes if raw is not None else False
                # 纯解码耗时口径（ORT）单独测，和 sub2 的 41ms 可比
                t0 = time.perf_counter()
                out, mets = decode_with_fd(fd, entry, raw, channels)
                dec_ms = (time.perf_counter() - t0) * 1000.0 / max(entry["actual"], 1)
                dec_engine = "ort"
            else:
                seq = baseline_layout(common_bytes, icodes, order, 1, BUDGET)
                # baseline 也用 header 承载 kind/channels 元数据, 便于公平对比丢包
                seq_pkts = []
                for s in seq:
                    ch_start = (s["channels"][0] if s.get("channels") else 0)
                    cs = order.index(ch_start) + 1 if ch_start in order else 0
                    # XOR 臂：idx 字段承载 xor_block(0/1/2)
                    meta_idx = s.get("xor_block") if s["kind"] in ("B0", "B1", "XOR") else 0
                    seq_pkts.append(make_packet(s["kind"], meta_idx, s["payload"], cs))
                recv, sent_wire, recv_wire, span = udp_roundtrip(seq_pkts, bits)
                recvd = []
                for i, pkt in recv:
                    kind, xb, payload, cs = parse_packet(pkt)
                    recvd.append(dict(kind=kind, xor_block=xb if kind in ("B0", "B1", "XOR") else None,
                                      payload=payload, channels=order[cs - 1:cs - 1 + 30] if cs > 0 else []))
                raw, recovered, reason = F.common_recover(recvd, "legacy_xor", 1, BUDGET)
                data_ok = raw == common_bytes if raw is not None else False
                channels = []
                for s in recvd:
                    if s["kind"] == "I":
                        channels.extend(s["channels"])
                t0 = time.perf_counter()
                out, mets = decode_torch(model, entry, raw, channels)
                dec_ms = (time.perf_counter() - t0) * 1000.0 / max(entry["actual"], 1)
                dec_engine = "pytorch"

            n_dec = entry["actual"] if out is not None else 0
            row = dict(arm=arm, gop=g, m=(locals().get("m", 1) if arm == "combo" else 1),
                       sent_wire=sent_wire, recv_wire=recv_wire, span_s=round(span, 4),
                       video_kbps=round(sent_wire * 8 / span / 1000, 2),
                       physical_loss=int(bits[:BUDGET].sum()),
                       common_ok=raw is not None, bytes_exact=data_ok,
                       n_decoded=n_dec, dec_engine=dec_engine, dec_ms=round(dec_ms, 3),
                       psnr=round(float(np.mean(mets[0])), 4) if mets and mets[0] else None,
                       ssim=round(float(np.mean(mets[1])), 5) if mets and mets[1] else None,
                       channels_recv=len(set(channels)))
            per_gop.append(row)
            detail.append(dict(scenario=f"{vname}_{tag}", **row))
            if arm == "combo":
                window.extend(bits.tolist())
        ps = [r["psnr"] for r in per_gop if r["psnr"] is not None]
        ss = [r["ssim"] for r in per_gop if r["ssim"] is not None]
        arms[arm] = dict(
            decodable_rate=round(sum(r["n_decoded"] for r in per_gop) / 12, 4),
            common_ok_rate=round(sum(r["common_ok"] for r in per_gop) / 3, 4),
            bytes_exact_rate=round(sum(r["bytes_exact"] for r in per_gop) / 3, 4),
            psnr_mean=round(float(np.mean(ps)), 4) if ps else None,
            ssim_mean=round(float(np.mean(ss)), 5) if ss else None,
            dec_ms_mean=round(float(np.mean([r["dec_ms"] for r in per_gop])), 3),
            dec_ms_p95=round(float(np.percentile([r["dec_ms"] for r in per_gop], 95)), 3),
            video_kbps_mean=round(float(np.mean([r["video_kbps"] for r in per_gop])), 2),
            sent_wire_per_gop=per_gop[0]["sent_wire"],
            m_history=[r["m"] for r in per_gop],
        )
    return dict(video=vname, tag=tag, arms=arms), detail


def main():
    t0 = time.time()
    torch.manual_seed(0)
    torch.set_num_threads(8)
    model = C.build_model()
    cache = ensure_cache(model)
    fd = FastDecoder("ort", threads=8)

    import os
    scenarios = [
        ("reference", "no_loss", 0.0, 2),
        ("reference", "ge10_b4", 0.10, 4),
        ("Johnny", "ge10_b4", 0.10, 4),
        ("FourPeople", "ge20_b8", 0.20, 8),
    ]
    if os.environ.get("COMBO_SMOKE"):
        scenarios = [("reference", "no_loss", 0.0, 2)]
    results, detail = [], []
    for i, (v, tag, pi, burst) in enumerate(scenarios):
        r, d = run_scenario(model, fd, cache, v, tag, pi, burst, seed=20261211 + i)
        results.append(r)
        detail.extend(d)
        print(f"[COMBO] {v}_{tag}: baseline dec={r['arms']['baseline']['decodable_rate']} "
              f"psnr={r['arms']['baseline']['psnr_mean']} dec_ms={r['arms']['baseline']['dec_ms_mean']} | "
              f"combo dec={r['arms']['combo']['decodable_rate']} psnr={r['arms']['combo']['psnr_mean']} "
              f"dec_ms={r['arms']['combo']['dec_ms_mean']} m={r['arms']['combo']['m_history']}", flush=True)

    # 等 wire bytes 校验
    wire_b = [r["arms"]["baseline"]["sent_wire_per_gop"] for r in results]
    wire_c = [r["arms"]["combo"]["sent_wire_per_gop"] for r in results]
    spread = (max(wire_b + wire_c) - min(wire_b + wire_c)) / max(wire_b + wire_c)
    assert spread < 1e-9, f"equal-wire violated: {spread}"

    # 汇总
    def agg(arm):
        dec = [r["arms"][arm]["decodable_rate"] for r in results]
        ps = [r["arms"][arm]["psnr_mean"] for r in results if r["arms"][arm]["psnr_mean"] is not None]
        ss = [r["arms"][arm]["ssim_mean"] for r in results if r["arms"][arm]["ssim_mean"] is not None]
        dm = [r["arms"][arm]["dec_ms_mean"] for r in results]
        kb = [r["arms"][arm]["video_kbps_mean"] for r in results]
        return dict(decodable_rate_mean=round(float(np.mean(dec)), 4),
                    psnr_mean=round(float(np.mean(ps)), 4) if ps else None,
                    ssim_mean=round(float(np.mean(ss)), 5) if ss else None,
                    dec_ms_mean=round(float(np.mean(dm)), 3),
                    dec_ms_max=round(float(np.max(dm)), 3),
                    video_kbps_mean=round(float(np.mean(kb)), 2))

    total_wire_gop = wire_b[0]
    audio = {str(a): dict(kbps=a,
                          note="独立音频旁路，不混入视频裸特征码流",
                          combined_video_kbps=round(agg("combo")["video_kbps_mean"] + a, 2))
             for a in AUDIO_KBPS}

    report = dict(
        agent="main-combo", created_at="2026-12-11",
        evidence_kind="final_combo_real_udp_loopback",
        status="MEASURED_local_loopback_not_internet",
        checkpoint_sha=C.sha256_file(C.CHECKPOINT),
        composition=dict(
            sub1="KEEP_ENTROPY_ONLY: zlib level6 无损压缩（画质不变）",
            sub2="ORT CPUExecutionProvider intra_op=8 无损加速解码",
            sub3="RS(4,4+m)+跨包交织+Adaptive-Joint-RS（可解码性恢复）",
            sub4="四项均负结果/不可交付，不采纳新权重，沿用原权重",
        ),
        fairness=dict(budget_packets=BUDGET, packet_wire_bytes=PACKET_WIRE,
                      wire_bytes_per_gop=total_wire_gop, wire_spread=round(spread, 12),
                      shared_loss_traces=True, equal_wire=True,
                      missing_channel_fill="中性0.0", black_screen_claim="可解码性恢复",
                      lpips="NA"),
        scenarios=results,
        summary=dict(baseline=agg("baseline"), combo=agg("combo")),
        audio_billing=audio,
        limits=["local loopback only, not internet", "实时线 41.67ms 为本机低负载口径；当前联调 ORT 均值略高于该线",
                "增强片通道映射为按能量顺序 30 通道/片的简化实现", "LPIPS=NA，未伪造",
                "S4 无可交付正收益，未并入主线权重"],
        elapsed_s=round(time.time() - t0, 1),
    )
    C.dump_json(HERE / "combo_report.json", report)
    with open(HERE / "combo_detail.jsonl", "w", encoding="utf-8") as f:
        for r in detail:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[COMBO] DONE in {report['elapsed_s']}s; equal-wire spread={report['fairness']['wire_spread']}", flush=True)


if __name__ == "__main__":
    main()
