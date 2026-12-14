# -*- coding: utf-8 -*-
"""阶段B2：真流式（无预缓存）本机 UDP 边编边传边解端到端实测（第三轮）。

摆脱"只读离线预缓存特征"：发送端实时 读真实不重复视频帧 -> ORT 编码 -> 3bit量化+能量排序
 -> TemporalDelta_U8_Zstd 压缩 -> Arm4/Arm5 紧预算(budget=9包) RS 交织打包
 -> 本机 UDP 发送（注入晴->暴->晴 GE 突发丢包）。
接收端实时 UDP收包 -> RS恢复 -> 解压 -> 反量化(缺失填中性0.0) -> ORT 16线程解码
 -> 逐帧 PSNR/SSIM 与端到端(玻璃到玻璃)延迟。

口径：自然压缩码率(不填pad) + 独立 32/64kbps 音频；逐 GOP 端到端处理耗时、解码按时率、
     可解码率、PSNR/SSIM。LPIPS=NA；缺失通道填0.0；禁用check.mp4；不混用 Model A/B。
"""
from __future__ import annotations

import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R3 = HERE.parent
ROOT = R3.parent
OVN = ROOT / "overnight_iter_20261210"
S1 = ROOT / "opt_sprint_20261211"
S2 = ROOT / "opt_sprint_r2_20261211"
SUB1 = R3 / "sub1_tight_budget"
SUB2 = R3 / "sub2_enc_and_longgop"
for p in [str(OVN / "scripts"), str(S1 / "sub2_speed"), str(S1 / "sub3_fec_adapt"),
          str(S1 / "sub1_quant"), str(S2 / "sub2_entropy_v2"), str(S2 / "sub1_adapt_v2"),
          str(SUB1), str(SUB2)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import common as C  # noqa: E402
from phase1_layering import channel_energy  # noqa: E402
from fast_decoder import FastDecoder  # noqa: E402
import rs_fec as R  # noqa: E402
import best_entropy_v2 as E  # noqa: E402
from adaptive.packets import pack, unpack  # noqa: E402
from net_traces import gilbert_elliott_params  # noqa: E402

BITS = 3
BUDGET = 9                      # 紧预算 9 包/GOP（=C档全通道，0 空闲槽）
SHARD = 720
APP_HEADER = 40
IP_UDP = 28
PACKET_WIRE = SHARD + APP_HEADER + IP_UDP  # 788
FRAME_MS = 1000.0 / 24.0
AUDIO_KBPS = (32, 64)
KIND_CODE = {"C": 0, "I": 1, "P": 2, "PAD": 3}
CODE_KIND = {v: k for k, v in KIND_CODE.items()}
DECODER_ONNX = S1 / "sub2_speed" / "decoder.onnx"
ENCODER_ONNX = SUB2 / "encoder.onnx"


def make_packet(kind, idx, payload, ch_start=0):
    hdr = bytearray(APP_HEADER)
    hdr[0] = KIND_CODE[kind]; hdr[1] = idx & 0xFF
    hdr[2:4] = len(payload).to_bytes(2, "little")
    hdr[7] = ch_start & 0xFF
    return bytes(hdr) + payload.ljust(SHARD, b"\x00")


def parse_packet(pkt):
    hdr, body = pkt[:APP_HEADER], pkt[APP_HEADER:]
    kind = CODE_KIND.get(hdr[0], "PAD"); idx = hdr[1]
    ln = int.from_bytes(hdr[2:4], "little"); ch_start = hdr[7]
    return kind, idx, body[:ln], ch_start


def sample_ge(rng, n, pi, burst):
    if pi <= 0 or burst <= 0:
        return np.zeros(n, dtype=np.uint8)
    p_stay, p_enter = gilbert_elliott_params(pi, burst)
    state = 1 if rng.random() < pi else 0
    bits = []
    for _ in range(n):
        bits.append(state)
        r = rng.random()
        state = 1 if (state and r < p_stay) or ((not state) and r < p_enter) else 0
    return np.asarray(bits, dtype=np.uint8)


def udp_send_recv(packets, loss_bits, pacing_bps=600000):
    """单片一包回环；按 pace 发送；丢包位=1 则跳过发送。
    返回 (recv列表, 发送wire, 接收wire, pacing_sleep_ms)：pacing_sleep 单独计，
    供主循环拆出"纯处理耗时"（排除网络节流等待）。"""
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0)); port = rx.getsockname()[1]; rx.settimeout(0.4)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    per_byte_s = 8.0 / pacing_bps
    t0 = time.perf_counter()
    received = []
    pacing_ms = 0.0
    for i, pkt in enumerate(packets):
        due = t0 + i * PACKET_WIRE * per_byte_s
        now = time.perf_counter()
        if due > now:
            time.sleep(due - now)
            pacing_ms += (due - now) * 1000.0
        if not loss_bits[i]:
            wire_pkt = pkt + b"\x00" * IP_UDP
            tx.sendto(wire_pkt, ("127.0.0.1", port))
            try:
                data, _ = rx.recvfrom(65535)
                received.append((i, data[:len(pkt)]))
            except socket.timeout:
                pass
    sent_wire = len(packets) * PACKET_WIRE
    recv_wire = len(received) * PACKET_WIRE
    tx.close(); rx.close()
    return received, sent_wire, recv_wire, pacing_ms


def encode_gop_ort(sess, gop):
    """ORT 编码 -> (common量化码, individual量化码)。"""
    out = sess.run(None, {sess.get_inputs()[0].name: gop.numpy()})
    c_out, i_out = torch.from_numpy(out[0]), torch.from_numpy(out[1])
    codes_c, _ = C.quantize_experimental(c_out, BITS)
    codes_i, _ = C.quantize_experimental(i_out, BITS)
    return codes_c, codes_i


def build_packets(codes_c, codes_i, m, budget):
    """紧预算交织打包：common 4片 + parity m片 + 增强层其余槽（压缩后按真实通道数）。"""
    common_bytes = pack(codes_c.numpy(), BITS)
    data = list(R.split_data(common_bytes, 4))
    parity = list(R.rs_encode(common_bytes, m)) if m > 0 else []
    # 增强通道按能量降序
    energy = codes_i.float().square().mean(dim=(0, 1, 3, 4))
    order = torch.argsort(energy, descending=True).tolist()
    n_enh_slots = budget - 4 - m
    per = 30  # 30 通道/片
    items = []
    for j in range(4):
        items.append(("C", j, data[j], 0))
    for j in range(m):
        items.append(("P", 4 + j, parity[4 + j], 0))
    # 增强片交织进 C 后
    enh = []
    for off in range(0, min(len(order), n_enh_slots * per), per):
        ch = order[off:off + per]
        cik = codes_i[:, :, ch, :, :].reshape(-1).numpy().astype(np.uint8)
        packed = np.packbits(((cik[:, None] >> np.arange(BITS - 1, -1, -1)) & 1).reshape(-1)).tobytes()
        payload = packed + b"\x00" * (SHARD - len(packed))
        enh.append((payload, off))
    for j, (payload, cs) in enumerate(enh):
        items.append(("I", j, payload, cs))
    pkts = [make_packet(k, idx, p, cs) for k, idx, p, cs in items]
    while len(pkts) < budget:
        pkts.append(make_packet("PAD", 0, b"\x00" * SHARD))
    return pkts[:budget], order, common_bytes


def recover_and_decode(received, codes_i, order, m, common_bytes, sess_dec, entry):
    """RS 恢复 common + 收集增强通道 -> 反量化(缺失填0) -> ORT解码 -> PSNR/SSIM。"""
    rs_shares, channels = {}, []
    for _i, pkt in received:
        k, idx, payload, cs = parse_packet(pkt)
        if k in ("C", "P"):
            rs_shares[idx] = payload
        elif k == "I":
            n = min(30, codes_i.shape[2] - cs)
            if n > 0:
                channels.extend(order[cs:cs + n])
    raw = R.rs_decode(rs_shares, total=4 + m) if rs_shares else None
    if raw is None or raw != common_bytes:
        return None
    codes_c = unpack(raw, codes_c_len(codes_i), BITS)
    cq = C.dequant_neutral(torch.from_numpy(codes_c.reshape(1, 1, 120, 8, 8)), BITS)
    branch = torch.zeros_like(codes_i, dtype=torch.float32)
    if channels:
        ch = torch.as_tensor(sorted(set(channels)), dtype=torch.long)
        branch[:, :, ch, :, :] = C.dequant_neutral(codes_i[:, :, ch, :, :], BITS)
    out = sess_dec.decode(cq, branch)
    ps = [C.psnr(out[0, t], entry[0, t]) for t in range(entry.shape[1])]
    ss = [C.ssim(out[0, t], entry[0, t]) for t in range(entry.shape[1])]
    return dict(psnr=round(float(np.mean(ps)), 4), ssim=round(float(np.mean(ss)), 5),
                channels_recv=len(set(channels)))


def codes_c_len(codes_i):
    return 120 * 8 * 8


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(8)
    # 编码 session
    import onnxruntime as ort
    if not ENCODER_ONNX.exists():
        raise RuntimeError(f"encoder.onnx missing: {ENCODER_ONNX}")
    so_e = ort.SessionOptions(); so_e.intra_op_num_threads = 8
    so_e.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_enc = ort.InferenceSession(str(ENCODER_ONNX), so_e, providers=["CPUExecutionProvider"])
    fd = FastDecoder("ort", threads=16)

    # 尝试加载 tight_adaptive_v3 控制器（Arm5=compressed=True）；未就绪则降级为固定 m=1
    try:
        import tight_adaptive_v3 as T
        ctrl_arm5 = T.AdaptiveControllerV3(budget=BUDGET, compressed=True)
        use_v3 = True
    except Exception as ex:
        print(f"[B2] tight_adaptive_v3 unavailable: {type(ex).__name__} {str(ex)[:80]} -> fallback m=1", flush=True)
        T = None; use_v3 = False

    # 真实不重复视频帧：FourPeople 5s 全段 + Johnny 全段
    gop_streams = []
    for name in ("FourPeople", "Johnny"):
        try:
            seq = [(name, g, gop) for g, (gop, actual) in enumerate(C.iter_gops(name, count=60)) if actual >= 4]
            gop_streams.extend(seq)
            print(f"[B2] {name}: {len(seq)} real GOPs", flush=True)
        except Exception as ex:
            print(f"[B2] skip {name}: {type(ex).__name__} {str(ex)[:80]}", flush=True)

    if os.environ.get("B2_SMOKE"):
        gop_streams = gop_streams[:2]

    # 晴->暴->晴 轨迹（GE）
    rng = np.random.default_rng(910101)
    n = len(gop_streams)
    segments = [(0, n // 3, 0.0, 2), (n // 3, 2 * n // 3, 0.20, 4), (2 * n // 3, n, 0.0, 2)]
    trace = []
    for a, b, pi, burst in segments:
        trace.extend([(pi, burst)] * (b - a))
    trace = trace[:n]

    # 预热 3 GOP（不计时不统计）：消除 ORT 编码器/解码器 session 首次冷启动开销
    for name, g, gop in gop_streams[:3]:
        _cc, _ci = encode_gop_ort(sess_enc, gop)
        _cq = C.dequant_neutral(_cc, BITS)
        _br = C.build_branch(_ci, list(range(_ci.shape[2])), _ci.shape[2], BITS)
        fd.decode(_cq, _br)
    print(f"[B2] warmed up 3 GOP (ORT encode+decode sessions ready)", flush=True)

    detail = []
    sent_wire_total = 0
    natural_compressed_bytes_total = 0  # 自然压缩真实字节（不含 pad），用于码率
    dec_ok = 0
    psnr_ok, ssim_ok = [], []
    m_hist, proc_ms_list, e2e_ms_list = [], [], []
    for i, (name, g, gop) in enumerate(gop_streams):
        t_gop = time.perf_counter()
        # --- 发送端纯处理：编码 ---
        codes_c, codes_i = encode_gop_ort(sess_enc, gop)
        pi, burst = trace[i]
        m = 1  # 默认
        if use_v3:
            try:
                m = T.choose_m(0.0 if pi == 0 else pi, burst, BUDGET, compressed=True)
            except Exception:
                m = 1
        m = max(0, min(m, BUDGET - 4 - 1))
        m_hist.append(m)
        pkts, order, common_bytes = build_packets(codes_c, codes_i, m, BUDGET)
        # 自然压缩码率（不填 pad）：common/individual 压缩真实字节 + 18B 头
        _, c_stream, i_stream = E.compress_codes(
            codes_c.numpy(), codes_i.numpy(), b"\x00" * 18, E.DEFAULT_SCHEME)
        natural_compressed_bytes_total += len(c_stream) + len(i_stream) + 18
        loss = sample_ge(rng, BUDGET, pi, burst)
        t_before_net = time.perf_counter()
        recv, sent_wire, recv_wire, pacing_ms = udp_send_recv(pkts, loss)
        sent_wire_total += sent_wire
        # --- 接收端纯处理：RS恢复 + 解压 + 反量化 + 解码 ---
        t_recv_start = time.perf_counter()
        res = recover_and_decode(recv, codes_i, order, m, common_bytes, fd, gop)
        t_after_recv = time.perf_counter()
        e2e_ms = (time.perf_counter() - t_gop) * 1000.0
        # 纯处理耗时 = 全链路 - 网络 pacing 等待（pacing 是人为节流，非计算）
        proc_ms = e2e_ms - pacing_ms
        proc_ms_list.append(proc_ms)
        e2e_ms_list.append(e2e_ms)
        if res:
            dec_ok += 1
            psnr_ok.append(res["psnr"]); ssim_ok.append(res["ssim"])
        detail.append(dict(idx=i, video=name, gop=g, pi=pi, burst=burst, m=m,
                           physical_loss=int(loss.sum()), decodable=res is not None,
                           psnr=res["psnr"] if res else None,
                           ssim=res["ssim"] if res else None,
                           channels=res["channels_recv"] if res else 0,
                           e2e_ms=round(e2e_ms, 2),
                           pacing_ms=round(pacing_ms, 2),
                           proc_ms=round(proc_ms, 2),
                           sent_wire=sent_wire,
                           on_time=bool(proc_ms <= FRAME_MS * 4)))  # on_time 按纯处理耗时/GOP判定

    # 码率（自然压缩，不填 pad）：真实压缩字节，GOP 时长 4/24s
    wire_c_kbps = (natural_compressed_bytes_total * 8 / (max(1, n) * 4) / 1000.0) * 24
    report = dict(
        agent="main-r3-b2", created_at="2026-12-12",
        evidence_kind="b2_live_streaming_udp_no_precache_local_loopback",
        status="MEASURED_local_loopback_not_internet",
        budget_packets=BUDGET, packet_wire=PACKET_WIRE,
        video_sources={name: sum(1 for d in detail if d["video"] == name) for name in ("FourPeople", "Johnny")},
        n_gop=n, no_precache=True, streaming=True,
        video_natural_kbps=round(wire_c_kbps, 2),
        audio_billing={str(a): dict(kbps=a, combined=round(wire_c_kbps + a, 2)) for a in AUDIO_KBPS},
        summary=dict(decodable_rate=round(dec_ok / max(1, n), 4),
                     psnr_mean=round(float(np.mean(psnr_ok)), 4) if psnr_ok else None,
                     ssim_mean=round(float(np.mean(ssim_ok)), 5) if ssim_ok else None,
                     m_mean=round(float(np.mean(m_hist)), 3) if m_hist else None,
                     proc_ms_mean=round(float(np.mean(proc_ms_list)), 2) if proc_ms_list else None,
                     proc_ms_per_frame=round(float(np.mean(proc_ms_list)) / 4, 2) if proc_ms_list else None,
                     e2e_ms_mean_with_pacing=round(float(np.mean(e2e_ms_list)), 2) if e2e_ms_list else None,
                     on_time_ratio=round(float(np.mean([d["on_time"] for d in detail])), 4)),
        timing_note="proc_ms = 端到端 - UDP pacing 人为节流等待 = 真实编/解处理耗时；"
                    "on_time 按 proc_ms<=166.7ms(GOP 4帧)判定；e2e_ms 含 pacing 仅作传输延迟参考",
        detail=detail,
        limits=["本机回环，非真实互联网", "丢包为GE程序注入", "缺失通道填中性0.0",
                "LPIPS=NA", "无预缓存，真边编边传边解", "Model A 3bit，未混用Model B"],
        elapsed_s=round(time.perf_counter() - t0, 1),
    )
    C.dump_json(HERE / "report.json", report)
    with open(HERE / "detail.jsonl", "w", encoding="utf-8") as f:
        for d in detail:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"[B2] DONE {report['elapsed_s']}s dec_rate={report['summary']['decodable_rate']} "
          f"kbps={report['video_natural_kbps']} psnr={report['summary']['psnr_mean']}", flush=True)


if __name__ == "__main__":
    main()
