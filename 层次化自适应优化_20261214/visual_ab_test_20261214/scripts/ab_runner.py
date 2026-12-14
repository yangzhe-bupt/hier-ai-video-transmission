# -*- coding: utf-8 -*-
"""单臂运行器：V0_Baseline（PyTorch+旧XOR+无压缩）或 V3_Final（ORT16+TemporalDelta+RS+Arm5）。

用法（必须独占 CPU 串行，一次一个进程）：
  python ab_runner.py --arm v0
  python ab_runner.py --arm v3
  python ab_runner.py --arm v0 --smoke      # 前3 GOP 烟雾

每版保存：frames_<arm>.npy (300,256,256,3 uint8)、detail_<arm>.jsonl、
report_<arm>.json。黑屏帧=像素值全0。缺失通道中性 0.0。逐帧 PSNR/SSIM 在 256x256。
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
import ab_common as A

import onnxruntime as ort
from fast_decoder import FastDecoder
import tight_adaptive_v3 as T

BITS, BUDGET = A.BITS, A.BUDGET
FRAMES_DIR = A.EXP / "frames"


# ---------------- V0/Baseline：PyTorch + 旧双块 XOR + 无压缩 + per_gop_energy ----------------
def v0_build(codes_c, codes_i, order):
    """旧双块 XOR：common 4片 -> B0(2片)+B1(2片)+XOR(2片)=6包；余 2 包增强。"""
    common = A.common_bytes_of(codes_c)
    data = list(R_split(common, 4))
    b0 = data[0] + data[1]
    b1 = data[2] + data[3]
    par = bytes(x ^ y for x, y in zip(b0, b1))
    pkts = []
    # 旧布局：B0a,B0b,B1a,B1b,XORa,XORb,I0,I1
    for j in range(2):
        pkts.append(A.make_packet("B0", j, b0[j * A.SHARD:(j + 1) * A.SHARD]))
    for j in range(2):
        pkts.append(A.make_packet("B1", j, b1[j * A.SHARD:(j + 1) * A.SHARD]))
    for j in range(2):
        pkts.append(A.make_packet("XOR", j, par[j * A.SHARD:(j + 1) * A.SHARD]))
    n_enh = BUDGET - 6   # 2 片，每片 30 通道
    enh_ch = []
    for s in range(n_enh):
        off = s * 30
        ch = order[off:off + 30]
        enh_ch.append(ch)
        codes = codes_i[:, :, ch, :, :].reshape(-1).numpy().astype(np.uint8)
        packed = np.packbits(((codes[:, None] >> np.arange(BITS - 1, -1, -1)) & 1).reshape(-1)).tobytes()
        pkts.append(A.make_packet("I", s, packed, ch_start=off))
    while len(pkts) < BUDGET:
        pkts.append(A.make_packet("PAD", 0, b"\x00" * A.SHARD))
    return pkts[:BUDGET], common, enh_ch


def R_split(common, k):
    import rs_fec as R
    return R.split_data(common, k)


def v0_recover(received, codes_i, order, n_enh_expected):
    """旧双块 XOR 恢复：两块齐→成功；一齐+XOR齐→恢复；否则黑屏。返回 (cq, channels) or None。"""
    b0 = [None, None]; b1 = [None, None]; px = [None, None]
    channels = []
    for _i, pkt in received:
        k, idx, payload, cs = A.parse_packet(pkt)
        if k == "B0" and idx < 2:
            b0[idx] = payload
        elif k == "B1" and idx < 2:
            b1[idx] = payload
        elif k == "XOR" and idx < 2:
            px[idx] = payload
        elif k == "I":
            off = cs
            channels.extend(order[off:off + 30])
    B0 = b"".join(x for x in b0 if x is not None)
    B1 = b"".join(x for x in b1 if x is not None)
    PX = b"".join(x for x in px if x is not None)
    b0_ok = len(B0) == 1440
    b1_ok = len(B1) == 1440
    px_ok = len(PX) == 1440
    if b0_ok and b1_ok:
        raw = B0 + B1; reason = "intact"
    elif px_ok and (b0_ok ^ b1_ok):
        if b0_ok:
            raw = B0 + bytes(x ^ y for x, y in zip(B0, PX)); reason = "xor_recovered"
        else:
            raw = bytes(x ^ y for x, y in zip(B1, PX)) + B1; reason = "xor_recovered"
    else:
        return None, None, "xor_failed"
    return A.cq_from_bytes(raw), channels, reason


# ---------------- V3/Final：ORT16 + TemporalDelta_U8_Zstd + RS(4,4+m) 交织 + Arm5 ----------------
def v3_build(codes_c, codes_i, m, order):
    """RS(4,4+m)：data 4片在 idx[0..3]，parity m片在 idx[4..4+m)，剩余槽增强。"""
    import rs_fec as R
    common = A.common_bytes_of(codes_c)
    data = list(R.split_data(common, 4))
    parity = list(R.rs_encode(common, m)) if m > 0 else []
    pkts = []
    for j in range(4):
        pkts.append(A.make_packet("C", j, data[j]))
    for j in range(m):
        pkts.append(A.make_packet("P", 4 + j, parity[4 + j]))
    n_enh = BUDGET - 4 - m
    channels = []
    for s in range(n_enh):
        off = s * 30
        ch = order[off:off + 30]
        channels.append(ch)
        codes = codes_i[:, :, ch, :, :].reshape(-1).numpy().astype(np.uint8)
        packed = np.packbits(((codes[:, None] >> np.arange(BITS - 1, -1, -1)) & 1).reshape(-1)).tobytes()
        pkts.append(A.make_packet("I", s, packed, ch_start=off))
    while len(pkts) < BUDGET:
        pkts.append(A.make_packet("PAD", 0, b"\x00" * A.SHARD))
    return pkts[:BUDGET], common, channels


def v3_recover(received, codes_i, order, m, common_expected):
    """RS 恢复 common + 增强通道；失败返回 None。"""
    import rs_fec as R
    shares, channels = {}, []
    for _i, pkt in received:
        k, idx, payload, cs = A.parse_packet(pkt)
        if k in ("C", "P"):
            shares[idx] = payload
        elif k == "I":
            off = cs
            channels.extend(order[off:off + 30])
    raw = R.rs_decode(shares, total=4 + m) if shares else None
    if raw is None or raw != common_expected:
        return None, None, "rs_failed"
    return A.cq_from_bytes(raw), channels, "rs_ok"


# ---------------- 主流程 ----------------
def make_sessions(arm):
    torch.set_num_threads(8)
    model = None
    sess_enc = None
    fd = None
    if arm == "v0":
        model = A.C.build_model()
    else:
        so = ort.SessionOptions(); so.intra_op_num_threads = 16
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_enc = ort.InferenceSession(str(A.ENCODER_ONNX), so, providers=["CPUExecutionProvider"])
        fd = FastDecoder("ort", threads=16)
    return model, sess_enc, fd


def encode_gop(arm, model, sess_enc, gop):
    if arm == "v0":
        common_t, individual_t = A.C.codec.encode(model, gop)
        codes_c, _ = A.C.quantize_experimental(common_t, BITS)
        codes_i, _ = A.C.quantize_experimental(individual_t, BITS)
    else:
        out = sess_enc.run(None, {sess_enc.get_inputs()[0].name: gop.numpy()})
        codes_c, _ = A.C.quantize_experimental(torch.from_numpy(out[0]), BITS)
        codes_i, _ = A.C.quantize_experimental(torch.from_numpy(out[1]), BITS)
    return codes_c, codes_i


def decode_gop(arm, model, fd, cq, branch):
    if arm == "v0":
        return A.C.codec.decode(model, (cq, branch))
    return fd.decode(cq, branch)


def run(arm, smoke=False):
    trace, loss_mat = A.load_trace()
    seq = A.load_video()
    if smoke:
        seq = seq[:3]
    model, sess_enc, fd = make_sessions(arm)
    frames_dir = FRAMES_DIR / arm
    frames_dir.mkdir(parents=True, exist_ok=True)

    # 预热 3 GOP（ORT 首次 session 开销），不计入输出
    for _k in range(3):
        g = seq[min(_k, len(seq) - 1)][2]
        cc, ci = encode_gop(arm, model, sess_enc, g)
        order = A.energy_order(ci)
        if arm == "v0":
            pkts, cmn, _ = v0_build(cc, ci, order)
            cq, ch, _ = v0_recover([(i, p) for i, p in enumerate(pkts)], ci, order, 2)
        else:
            pkts, cmn, _ = v3_build(cc, ci, 0, order)
            cq, ch, _ = v3_recover([(i, p) for i, p in enumerate(pkts)], ci, order, 0, cmn)
        if cq is not None:
            decode_gop(arm, model, fd, cq, A.branch_from(ci, ch))
    print(f"[{arm}] warmed 3 GOP", flush=True)

    detail, gt_frames, rec_frames = [], [], []
    sent_wire_total = recv_wire_total = 0
    natural_bytes_total = 0
    enc_ms_all, dec_ms_all, proc_ms_all, e2e_ms_all = [], [], [], []
    dec_ok = 0

    for i, (name, gi, gop) in enumerate(seq):
        t_gop = time.perf_counter()
        # --- 发送端编码 ---
        t_enc = time.perf_counter()
        codes_c, codes_i = encode_gop(arm, model, sess_enc, gop)
        order = A.energy_order(codes_i)
        m = 0
        if arm == "v0":
            pkts, cmn, enh_ch = v0_build(codes_c, codes_i, order)
            # V0 无压缩：自然字节=raw 3bit 打包（common + 增强有效字节）
            natural = len(cmn) + sum(len(p[40:40 + int.from_bytes(p[2:4], "little")])
                                     for p in pkts if A.parse_packet(p)[0] == "I")
        else:
            seg = A.seg_of(i)
            pi, burst = (0.0, 2) if seg != "storm" else (0.15, 4)
            m = T.choose_m(pi, burst, BUDGET, compressed=True)
            m = max(0, min(m, T.cap_m(BUDGET)))
            pkts, cmn, enh_ch = v3_build(codes_c, codes_i, m, order)
            # 自然压缩字节（不填 pad）：真实 zstd 压缩字节 + 18B 头
            from best_entropy_v2 import compress_codes
            _wc, cs, ix = compress_codes(codes_c.numpy(), codes_i.numpy(), b"\x00" * 18, "TemporalDelta_U8_Zstd")
            natural = len(cs) + len(ix) + 18
        enc_ms = (time.perf_counter() - t_enc) * 1000.0 / 4.0
        natural_bytes_total += natural

        # --- UDP 发送（两版共用同一丢包位，严格公平）---
        loss = loss_mat[i]
        t_net = time.perf_counter()
        received, sent_wire, recv_wire, pacing_ms = A.udp_send_recv(pkts, loss)
        sent_wire_total += sent_wire
        recv_wire_total += recv_wire

        # --- 接收端恢复 + 解码 ---
        t_dec = time.perf_counter()
        if arm == "v0":
            cq, channels, reason = v0_recover(received, codes_i, order, 2)
        else:
            cq, channels, reason = v3_recover(received, codes_i, order, m, cmn)
        black = cq is None
        if not black:
            branch = A.branch_from(codes_i, channels)
            out = decode_gop(arm, model, fd, cq, branch)
            ps, ss = A.metrics_frames(out, gop, black=False)
            rec_u8 = np.stack([A.tensor_to_u8(out[0, t]) for t in range(4)])
        else:
            ps = [A.C.psnr(torch.zeros_like(gop[0, t]), gop[0, t]) for t in range(4)]
            ss = [float(A.C.ssim(torch.zeros_like(gop[0, t]), gop[0, t])) for t in range(4)]
            rec_u8 = np.zeros((4, 256, 256, 3), dtype=np.uint8)
        dec_ms = (time.perf_counter() - t_dec) * 1000.0 / 4.0
        e2e_ms = (time.perf_counter() - t_gop) * 1000.0
        proc_ms = e2e_ms - pacing_ms   # 扣掉 UDP 人为节流等待

        if not black:
            dec_ok += 1
        enc_ms_all.append(enc_ms); dec_ms_all.append(dec_ms)
        proc_ms_all.append(proc_ms); e2e_ms_all.append(e2e_ms)
        gt_frames.append(A.gt_u8(gop)); rec_frames.append(rec_u8)

        detail.append(dict(
            idx=i, video=name, gop_in_video=gi, seg=A.seg_of(i),
            m=m if arm == "v3" else None,
            physical_loss=int(loss.sum()), loss_positions=np.where(loss == 1)[0].tolist(),
            sent_wire=sent_wire, recv_wire=recv_wire, natural_bytes=natural,
            recover=reason, black=bool(black), decodable=not black,
            channels_kept=int(len(set(channels))) if (not black and channels) else 0,
            psnr=round(float(np.mean(ps)), 4), ssim=round(float(np.mean(ss)), 5),
            psnr_frames=[round(float(x), 4) for x in ps],
            ssim_frames=[round(float(x), 5) for x in ss],
            enc_ms=round(enc_ms, 3), dec_ms=round(dec_ms, 3),
            proc_ms=round(proc_ms, 2), e2e_ms=round(e2e_ms, 2), pacing_ms=round(pacing_ms, 2),
        ))
        if (i + 1) % 15 == 0 or i == len(seq) - 1:
            print(f"[{arm}] {i+1}/{len(seq)} seg={A.seg_of(i)} black={black} "
                  f"psnr={detail[-1]['psnr']} m={m}", flush=True)

    gt = np.concatenate(gt_frames, axis=0)
    rec = np.concatenate(rec_frames, axis=0)
    assert gt.shape == (len(seq) * 4, 256, 256, 3), gt.shape
    np.save(frames_dir / "gt.npy", gt)
    np.save(frames_dir / "recon.npy", rec)

    n = len(seq)
    secs = n * 4 / 24.0
    report = dict(
        arm=arm, created_at="2026-12-14", n_gop=n, n_frame=n * 4,
        video_sources={"FourPeople": sum(1 for d in detail if d["video"] == "FourPeople"),
                       "Johnny": sum(1 for d in detail if d["video"] == "Johnny")},
        budget_packets=BUDGET, packet_wire=A.PACKET_WIRE, wire_per_gop=A.WIRE_PER_GOP,
        spread=0.0, no_precache=True, local_loopback=True,
        engine=("PyTorch-8thread+legacyXOR+no-compress+per_gop_energy" if arm == "v0"
                else "ORT-FP32-16thread+TemporalDelta_U8_Zstd+RS(4,4+m)+Arm5"),
        sent_wire_total=sent_wire_total, recv_wire_total=recv_wire_total,
        natural_bytes_total=natural_bytes_total,
        natural_kbps=round(natural_bytes_total * 8 / secs / 1000.0, 2),
        wire_kbps=round(sent_wire_total * 8 / secs / 1000.0, 2),
        audio_billing={str(a): round(natural_bytes_total * 8 / secs / 1000.0 + a, 2)
                       for a in A.AUDIO_KBPS},
        summary=dict(
            decodable_rate=round(dec_ok / n, 4),
            black_gops=n - dec_ok,
            enc_ms_per_frame=round(float(np.mean(enc_ms_all)), 3),
            dec_ms_per_frame=round(float(np.mean(dec_ms_all)), 3),
            proc_ms_per_frame=round(float(np.mean(proc_ms_all)), 3),
            e2e_ms_per_frame=round(float(np.mean(e2e_ms_all)), 3),
        ),
        limits=["本机回环非真实互联网", "丢包为GE程序注入且两版逐包共用同一轨迹",
                "缺失通道填中性0.0", "LPIPS=NA", "Model A 3bit 未混用 Model B",
                "可解码性恢复不等于画质提升", "禁循环拼接，真实不重复GOP"],
        detail=detail,
    )
    A.dump_json(A.EXP / f"report_{arm}.json", report)
    with open(A.EXP / f"detail_{arm}.jsonl", "w", encoding="utf-8") as f:
        for d in detail:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"[{arm}] DONE dec_rate={report['summary']['decodable_rate']} "
          f"natural_kbps={report['natural_kbps']} proc_ms/f={report['summary']['proc_ms_per_frame']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["v0", "v3"], required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run(args.arm, args.smoke)
