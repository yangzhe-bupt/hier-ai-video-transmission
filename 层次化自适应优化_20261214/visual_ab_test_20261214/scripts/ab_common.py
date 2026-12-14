# -*- coding: utf-8 -*-
"""V0 vs V3 视觉 A/B 实验公共协议：路径/包协议/UDP/视频/指标。

铁律：缺失通道填中性 0.0；Model A 3bit；4 独立视频禁用 check.mp4；
LPIPS=NA；本机回环非互联网；可解码性恢复 != 画质提升。
本模块只读引用既有模块，所有产物写入 visual_ab_test_20261214/。
"""
from __future__ import annotations
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent
OVN = ROOT / "overnight_iter_20261210"
S1 = ROOT / "opt_sprint_20261211"
S2 = ROOT / "opt_sprint_r2_20261211"
R3 = ROOT / "opt_sprint_r3_20261212"
SUB1 = R3 / "sub1_tight_budget"
SUB2 = R3 / "sub2_enc_and_longgop"
for _p in [str(OVN / "scripts"), str(S1 / "sub2_speed"), str(S1 / "sub3_fec_adapt"),
           str(S1 / "sub1_quant"), str(S2 / "sub2_entropy_v2"), str(S2 / "sub1_adapt_v2"),
           str(SUB1), str(SUB2)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common as C               # noqa: E402
import rs_fec as R               # noqa: E402
import best_entropy_v2 as E      # noqa: E402
from adaptive.packets import pack, unpack  # noqa: E402

# ---- 常量：两版完全一致的预算与包口径 ----
BITS = 3
BUDGET = 8
SHARD = 720
APP_HEADER = 40
IP_UDP = 28
PACKET_WIRE = SHARD + APP_HEADER + IP_UDP   # 788B
WIRE_PER_GOP = BUDGET * PACKET_WIRE          # 6304B
FRAME_MS = 1000.0 / 24.0
AUDIO_KBPS = (32, 64)
N_GOP = 75
N_FRAME = N_GOP * 4                          # 300

# 统一包类型码（扩展 B2 的 C/I/P/PAD，加入旧版双块 XOR 的 B0/B1/XOR）
KIND_CODE = {"C": 0, "I": 1, "P": 2, "PAD": 3, "B0": 4, "B1": 5, "XOR": 6}
CODE_KIND = {v: k for k, v in KIND_CODE.items()}

DECODER_ONNX = S1 / "sub2_speed" / "decoder.onnx"
ENCODER_ONNX = SUB2 / "encoder.onnx"
TRACE_PATH = EXP / "loss_trace.json"


def make_packet(kind, idx, payload, ch_start=0):
    hdr = bytearray(APP_HEADER)
    hdr[0] = KIND_CODE[kind]
    hdr[1] = idx & 0xFF
    hdr[2:4] = len(payload).to_bytes(2, "little")
    hdr[7] = ch_start & 0xFF
    return bytes(hdr) + payload.ljust(SHARD, b"\x00")


def parse_packet(pkt):
    hdr, body = pkt[:APP_HEADER], pkt[APP_HEADER:]
    kind = CODE_KIND.get(hdr[0], "PAD")
    idx = hdr[1]
    ln = int.from_bytes(hdr[2:4], "little")
    ch_start = hdr[7]
    return kind, idx, body[:ln], ch_start


def load_trace():
    d = json.loads(TRACE_PATH.read_text(encoding="utf-8"))
    mat = np.asarray(d["matrix"], dtype=np.uint8)
    assert mat.shape == (N_GOP, BUDGET), mat.shape
    return d, mat


def load_video():
    """FourPeople 前 60 个真实满帧 GOP + Johnny 前 15 个 = 75 GOP / 300 帧，禁循环。"""
    seq = []
    fp = [(g, a) for g, a in C.iter_gops("FourPeople", count=80) if a >= 4][:60]
    jn = [(g, a) for g, a in C.iter_gops("Johnny", count=80) if a >= 4][:15]
    assert len(fp) == 60 and len(jn) == 15, (len(fp), len(jn))
    for name, part in (("FourPeople", fp), ("Johnny", jn)):
        for gi, (g, a) in enumerate(part):
            assert g.shape == (1, 4, 3, 256, 256) and a == 4
            seq.append((name, gi, g))
    assert len(seq) == N_GOP
    return seq


def seg_of(i):
    if i <= 24:
        return "sunny"
    if i <= 49:
        return "storm"
    return "recovery"


def udp_send_recv(packets, loss_bits, pacing_bps=600000):
    """单片一包回环；loss_bits[i]=1 则跳过发送（模拟丢包）。
    返回 (received[(idx,raw_pkt)], sent_wire, recv_wire, pacing_sleep_ms)。"""
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0)); port = rx.getsockname()[1]; rx.settimeout(0.4)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    per_byte_s = 8.0 / pacing_bps
    t0 = time.perf_counter()
    received, pacing_ms = [], 0.0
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
    tx.close(); rx.close()
    return received, len(packets) * PACKET_WIRE, len(received) * PACKET_WIRE, pacing_ms


def tensor_to_u8(t):
    """重建帧张量 [3,256,256] float 0..1 -> uint8 HWC。"""
    return (t.detach().cpu().clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).numpy()


def gt_u8(gop):
    """GT GOP [1,4,3,256,256] -> (4,256,256,3) uint8。"""
    return np.stack([tensor_to_u8(gop[0, t]) for t in range(4)])


def metrics_frames(out, gop, black=False):
    """逐帧 PSNR/SSIM（256x256）。out: [1,4,3,256,256] float；gop 同。"""
    ps, ss = [], []
    for t in range(4):
        if black:
            ps.append(C.psnr(torch.zeros_like(gop[0, t]), gop[0, t]))
            ss.append(float(C.ssim(torch.zeros_like(gop[0, t]), gop[0, t])))
        else:
            ps.append(C.psnr(out[0, t], gop[0, t]))
            ss.append(float(C.ssim(out[0, t], gop[0, t])))
    return ps, ss


def dump_json(path, obj):
    C.dump_json(path, obj)


def common_bytes_of(codes_c):
    return pack(codes_c.numpy(), BITS)


def cq_from_bytes(raw):
    codes = unpack(raw, 120 * 8 * 8, BITS)
    return C.dequant_neutral(torch.from_numpy(codes.reshape(1, 1, 120, 8, 8)), BITS)


def branch_from(codes_i, channels):
    """按收到的增强通道索引填中性反量化，缺失填 0.0。"""
    branch = torch.zeros_like(codes_i, dtype=torch.float32)
    if channels:
        ch = torch.as_tensor(sorted(set(int(x) for x in channels)), dtype=torch.long)
        ch = ch[ch < codes_i.shape[2]]
        branch[:, :, ch, :, :] = C.dequant_neutral(codes_i[:, :, ch, :, :], BITS)
    return branch


def energy_order(codes_i):
    e = codes_i.float().square().mean(dim=(0, 1, 3, 4))
    return torch.argsort(e, descending=True).tolist()
