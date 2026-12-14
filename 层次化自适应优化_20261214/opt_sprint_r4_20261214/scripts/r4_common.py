# -*- coding: utf-8 -*-
"""第四轮公共协议：路径/包/双向UDP/反馈包/RS打包恢复/指标。

复用前几轮已验证模块，不改动任何既有文件。所有产物写入 opt_sprint_r4_20261214/。
铁律：缺失通道填中性 0.0；Model A 3bit；4 独立视频禁 check.mp4；LPIPS=NA；
      本机回环非真实互联网；可解码性恢复 != 画质提升。
"""
from __future__ import annotations
import json
import socket
import struct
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
VAB = ROOT / "visual_ab_test_20261214"
SUB1 = R3 / "sub1_tight_budget"
SUB2 = R3 / "sub2_enc_and_longgop"
for _p in [str(OVN / "scripts"), str(S1 / "sub2_speed"), str(S1 / "sub3_fec_adapt"),
           str(S1 / "sub1_quant"), str(S2 / "sub2_entropy_v2"), str(S2 / "sub1_adapt_v2"),
           str(SUB1), str(SUB2), str(VAB / "scripts"), str(HERE)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common as C               # noqa: E402
import rs_fec as R               # noqa: E402
import best_entropy_v2 as E      # noqa: E402
import ab_common as A            # noqa: E402
from adaptive.packets import pack, unpack  # noqa: E402

BITS = 3
SHARD = 720
APP_HEADER = 40
IP_UDP = 28
PACKET_WIRE = SHARD + APP_HEADER + IP_UDP   # 788B
FRAME_MS = 1000.0 / 24.0
AUDIO_KBPS = (32, 64)
N_GOP = 75
N_FRAME = N_GOP * 4
WIRE_PER_GOP_BUDGET = {8: 8 * PACKET_WIRE, 9: 9 * PACKET_WIRE}  # 6304 / 7092

# 反馈包 payload 结构（15B，含 IP/UDP 头共 43B <= 48B）：
#   gop_idx(uint32) + bitmap0/1/2(uint16×3) + decodable_flag(uint8) + recv_bytes(uint16) + recv_span_ms(uint16)
FB_FMT = "<IHHHBHH"
FB_PAYLOAD_LEN = struct.calcsize(FB_FMT)   # 15
FB_WIRE = FB_PAYLOAD_LEN + IP_UDP           # 43

DECODER_ONNX = S1 / "sub2_speed" / "decoder.onnx"
ENCODER_ONNX = SUB2 / "encoder.onnx"


# ---------------- 轨迹 ----------------
def load_trace(budget: int):
    d = json.loads((EXP / f"loss_trace_b{budget}.json").read_text(encoding="utf-8"))
    mat = np.asarray(d["matrix"], dtype=np.uint8)
    fb_drop = np.asarray(d["feedback_drop"], dtype=np.uint8)
    assert mat.shape == (N_GOP, budget) and fb_drop.shape == (N_GOP,), (mat.shape, fb_drop.shape)
    return d, mat, fb_drop


def seg_pi(i: int) -> float:
    if i < 25:
        return 0.0
    if i < 50:
        return 0.20
    return 0.0


def seg_name(i: int) -> str:
    # 工程直白分段名（战报/HUD 用，禁比喻）
    if i < 25:
        return "zero_loss"
    if i < 50:
        return "burst_loss_20pct"
    return "recovered_zero_loss"


# ---------------- 反馈包 ----------------
def make_feedback(gop_idx, bitmaps3, decodable, recv_bytes, recv_span_ms):
    """bitmaps3: 长度 3 的逐包丢包位图(1=丢)，不足 16 位补 0；本 GOP 在 bitmaps3[0]。"""
    bm = [sum((int(x) & 1) << k for k, x in enumerate(list(b)[:16])) for b in bitmaps3]
    return struct.pack(FB_FMT, int(gop_idx) & 0xFFFFFFFF, bm[0], bm[1], bm[2],
                       int(bool(decodable)), int(recv_bytes) & 0xFFFF, int(recv_span_ms) & 0xFFFF)


def parse_feedback(payload):
    gop_idx, b0, b1, b2, dec, rb, span = struct.unpack(FB_FMT, payload[:FB_PAYLOAD_LEN])
    return dict(gop_idx=int(gop_idx),
                bitmaps3=[[(b >> k) & 1 for k in range(16)] for b in (b0, b1, b2)],
                decodable=bool(dec), recv_bytes=int(rb), recv_span_ms=int(span))


def drain_feedback(fb_rx, budget):
    """发送端 drain 反馈端口（已 settimeout 20ms），返回 (最新反馈 dict, 收到包数, 等待耗时ms)。"""
    t0 = time.perf_counter()
    got = []
    while True:
        try:
            data, _ = fb_rx.recvfrom(65535)
            got.append(parse_feedback(data))
        except socket.timeout:
            break
        except BlockingIOError:
            break
    wait_ms = (time.perf_counter() - t0) * 1000.0
    if not got:
        return None, 0, wait_ms
    # 取 gop_idx 最大的反馈（最新 GOP 的真实观测）
    latest = max(got, key=lambda d: d["gop_idx"])
    # 取该反馈的本 GOP 位图（bitmap0），裁到 budget 长度；1=丢包，直接喂控制器 update
    loss_bits = latest["bitmaps3"][0][:budget]
    return dict(gop_idx=latest["gop_idx"], loss_bits=loss_bits,
                decodable=latest["decodable"], recv_bytes=latest["recv_bytes"],
                recv_span_ms=latest["recv_span_ms"], packets=len(got)), len(got), wait_ms


# ---------------- 打包/恢复（RS Arm5）----------------
def common_bytes_of(codes_c):
    return pack(codes_c.numpy(), BITS)


def energy_order(codes_i):
    e = codes_i.float().square().mean(dim=(0, 1, 3, 4))
    return torch.argsort(e, descending=True).tolist()


def rs_build(codes_c, codes_i, m, order, budget):
    """RS(4,4+m)：data 4 片 + parity m 片 + 增强槽（30 通道/片），补足 budget 包。"""
    common = common_bytes_of(codes_c)
    data = list(R.split_data(common, 4))
    parity = list(R.rs_encode(common, m)) if m > 0 else []
    pkts = []
    for j in range(4):
        pkts.append(A.make_packet("C", j, data[j]))
    for j in range(m):
        pkts.append(A.make_packet("P", 4 + j, parity[4 + j]))
    n_enh = budget - 4 - m
    channels = []
    for s in range(n_enh):
        off = s * 30
        ch = order[off:off + 30]
        channels.append(ch)
        codes = codes_i[:, :, ch, :, :].reshape(-1).numpy().astype(np.uint8)
        packed = np.packbits(((codes[:, None] >> np.arange(BITS - 1, -1, -1)) & 1).reshape(-1)).tobytes()
        pkts.append(A.make_packet("I", s, packed, ch_start=off))
    while len(pkts) < budget:
        pkts.append(A.make_packet("PAD", 0, b"\x00" * SHARD))
    return pkts[:budget], common, channels


def rs_recover(received, codes_i, order, m, common_expected, budget):
    """RS 恢复 common + 增强通道；失败返回 (None, None, reason)。"""
    shares, channels = {}, []
    for _i, pkt in received:
        k, idx, payload, cs = A.parse_packet(pkt)
        if k in ("C", "P"):
            shares[idx] = payload
        elif k == "I":
            channels.extend(order[cs:cs + 30])
    raw = R.rs_decode(shares, total=4 + m) if shares else None
    if raw is None or raw != common_expected:
        return None, None, "rs_failed"
    return A.cq_from_bytes(raw), channels, "rs_ok"


def branch_from(codes_i, channels):
    return A.branch_from(codes_i, channels)


# ---------------- 指标 ----------------
def gt_u8(gop):
    return A.gt_u8(gop)


def tensor_to_u8(t):
    return A.tensor_to_u8(t)


def black_u8(gop):
    return np.zeros((4, 256, 256, 3), dtype=np.uint8)


def frame_psnr_ssim(rec_u8, gop):
    """rec_u8: (4,256,256,3) uint8 vs gop [1,4,3,256,256] float -> 逐帧 PSNR/SSIM。"""
    ps, ss = [], []
    for t in range(4):
        a = torch.from_numpy(rec_u8[t].astype(np.float32) / 255.0).permute(2, 0, 1)
        b = gop[0, t]
        ps.append(C.psnr(a, b))
        ss.append(float(C.ssim(a, b)))
    return ps, ss


def dump_json(path, obj):
    C.dump_json(path, obj)
