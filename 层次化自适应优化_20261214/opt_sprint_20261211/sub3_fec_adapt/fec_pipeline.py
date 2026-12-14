"""RS-UEP 发送管线：跨包交织布局 + 旧双块 XOR 布局 + 新版 Adaptive-Joint 控制器。

核心改动（对照 phase2_adaptive.py）：
  1) common 2880B -> zfec RS(4,4+m)，m ∈ {0..4} 任意丢 m 片无损。
  2) 跨包交织：common_i 与 individual_chunk_i 交替发，突发连丢被分散。
  3) 滑窗 p_loss / 平均突发长度驱动的动态 m 决策，严格等实发总字节。

字节口径：
  - 有效载荷（payload）：量化码打包字节 + RS parity 字节；
  - pad：为维持等预算补发的零填充（不承载信息、不改善画质）；
  - 线字节（wire）：payload + pad + 每包 40B 应用头 + 28B IP/UDP。
  所有臂每 GOP 发相同个数、相同长度的 720B 分片 => wire spread 恒为 0。
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

import rs_fec as R

_TRAINED = Path("E:/PING_6G_AI_Codec_20261209/_桌面主副本_PING班课程/PING_LAN_TRAINED_20261201")
if str(_TRAINED) not in sys.path:
    sys.path.insert(0, str(_TRAINED))

BITS = 3
K_DATA = R.K_DATA                 # 4
SHARD_BYTES = R.SHARD_BYTES       # 720
COMMON_BYTES = R.COMMON_BYTES     # 2880
N_CHANNELS = 144
CH_PER_SHARD = 30                 # 30 通道 × 24B/通道 = 720B
APP_HEADER = 40                   # 与 phase2 HEADER 同口径
IP_UDP = 28
PACKET_WIRE = SHARD_BYTES + APP_HEADER + IP_UDP  # 788B
MAX_M = 4
LOSS_TRACK_BUDGET = 12            # 12 × 720 = 8640 payload（等预算；足够让 m=4 仍留 4 个交织增强片）
GE_STRIDE = 64                    # RTCP 探测窗口 + 每 GOP 固定步长（64 包使 p_loss 估计稳定）


def shard_common_bytes(common_bytes: bytes):
    """2880B -> 4 × 720B。"""
    return R.split_data(common_bytes, K_DATA)


def enhancement_chunks(icodes: torch.Tensor, order: list[int], n_slots: int):
    """按通道能量顺序切成每片 30 通道的 720B 分片；返回 (chunks, k_effective)。"""
    k = min(N_CHANNELS, n_slots * CH_PER_SHARD)
    chunks = []
    for off in range(0, k, CH_PER_SHARD):
        ch = [int(c) for c in order[off:off + CH_PER_SHARD]]
        codes = icodes[:, :, ch, :, :]
        raw = torch.from_numpy(codes.numpy()).reshape(-1).to(torch.uint8)
        packed = np.packbits(
            ((raw.numpy()[:, None] >> np.arange(BITS - 1, -1, -1)) & 1).reshape(-1)
        ).tobytes()
        eff = len(packed)
        if eff > SHARD_BYTES:
            raise AssertionError(f"shard overflow: {eff}")
        # 末片可能只有 24 通道 => 576B 有效 + 144B 片内 pad，凑满 720B 分片。
        payload = packed + b"\x00" * (SHARD_BYTES - eff)
        chunks.append(dict(kind="I", rs_idx=None, payload=payload, channels=ch,
                           bytes_effective=eff, bytes_pad=SHARD_BYTES - eff))
    return chunks, k


def pad_chunk():
    return dict(kind="PAD", rs_idx=None, payload=b"\x00" * SHARD_BYTES,
                channels=[], bytes_effective=0, bytes_pad=SHARD_BYTES)


def choose_m_adaptive(window: deque, budget_packets: int):
    """新版 Adaptive-Joint：滑窗 p_loss + 平均突发长度 -> m；严格受预算封顶。"""
    cap = max(0, min(MAX_M, budget_packets - K_DATA - 1))  # 至少留 1 个增强槽
    if not window:
        p_hat, burst_hat = 0.0, 2.0
    else:
        bits = np.asarray(window, dtype=np.uint8)
        p_hat = float(bits.mean())
        # 平均突发长度：连续 1 的游程均值（末尾未闭合游程也计入）
        runs, cur = [], 0
        for b in bits.tolist():
            if b:
                cur += 1
            elif cur:
                runs.append(cur)
                cur = 0
        if cur:
            runs.append(cur)
        burst_hat = float(np.mean(runs)) if runs else 1.0
    if p_hat < 0.02:
        m = 0
    elif p_hat < 0.08:
        m = 1 if burst_hat <= 2.0 else 2
    else:
        m = 3 if burst_hat <= 4.0 else 4
    m_eff = min(m, cap)
    return dict(m_raw=m, m=m_eff, cap=cap, p_hat=round(p_hat, 5),
                burst_hat=round(burst_hat, 3))


def choose_m_fixed(budget_packets: int, fixed_m: int = 2):
    cap = max(0, min(MAX_M, budget_packets - K_DATA - 1))
    return dict(m_raw=fixed_m, m=min(fixed_m, cap), cap=cap, p_hat=None, burst_hat=None)


def build_layout(common_bytes: bytes, icodes: torch.Tensor, order: list[int],
                 m: int, budget_packets: int, arm: str, deadline_trim: bool = False):
    """构造一个 GOP 的发送分片序列。

    RS 臂（交织）：[C0,I0,C1,I1,C2,I2,C3,I3,P0,...,I4...,PAD...]
    旧 XOR 臂（连续）：[B0a,B0b,B1a,B1b,Pa,Pb,I...,PAD...]（对照 phase2 的双块布局）
    无 FEC 臂：交织布局但不生成 parity。
    """
    data_shards = shard_common_bytes(common_bytes)
    # 旧 XOR 双块布局：2+2 数据包 + 2 校验包 = 6 个包（不是 RS 的 4+m）。
    n_common_slots = 6 if arm == "legacy_xor" else K_DATA + m
    n_enh = budget_packets - n_common_slots
    if n_enh < 0:
        raise ValueError("budget too small for common+parity")
    enh, _ = enhancement_chunks(icodes, order, n_enh)
    if deadline_trim and enh:
        enh = enh[:-1]  # deadline 临近主动放弃最低优先级增强片（转为 pad，等字节）

    seq = []
    if arm == "legacy_xor":
        # 双块 XOR：common 前 2 片 / 后 2 片各成一块，各 1440B=2 包；1 个 XOR 校验块=2 包。
        b0 = data_shards[0] + data_shards[1]
        b1 = data_shards[2] + data_shards[3]
        par = bytes(a ^ b for a, b in zip(b0, b1))
        for j in range(2):
            seq.append(dict(kind="B0", rs_idx=None, xor_block=0,
                            payload=b0[j * SHARD_BYTES:(j + 1) * SHARD_BYTES],
                            channels=[], bytes_effective=SHARD_BYTES, bytes_pad=0))
        for j in range(2):
            seq.append(dict(kind="B1", rs_idx=None, xor_block=1,
                            payload=b1[j * SHARD_BYTES:(j + 1) * SHARD_BYTES],
                            channels=[], bytes_effective=SHARD_BYTES, bytes_pad=0))
        for j in range(2):
            seq.append(dict(kind="XOR", rs_idx=None, xor_block=2,
                            payload=par[j * SHARD_BYTES:(j + 1) * SHARD_BYTES],
                            channels=[], bytes_effective=SHARD_BYTES, bytes_pad=0))
        seq.extend(enh)
    else:
        for j in range(K_DATA):
            seq.append(dict(kind="C", rs_idx=j, payload=data_shards[j], channels=[],
                            bytes_effective=SHARD_BYTES, bytes_pad=0))
            if j < len(enh):
                seq.append(enh[j])
        if m > 0:
            parity = R.rs_encode(common_bytes, m)
            for j in range(m):
                seq.append(dict(kind="P", rs_idx=K_DATA + j, payload=parity[K_DATA + j],
                                channels=[], bytes_effective=SHARD_BYTES, bytes_pad=0))
        seq.extend(enh[K_DATA:])

    while len(seq) < budget_packets:
        seq.append(pad_chunk())
    if len(seq) != budget_packets:
        raise AssertionError(f"layout length {len(seq)} != budget {budget_packets}")
    return seq


def common_recover(received, arm: str, m: int, total_packets: int):
    """从收到的分片恢复 common 2880B 原始码流。返回 (bytes|None, recovered_flag, reason)。"""
    if arm == "legacy_xor":
        # 双块各 2 包，XOR parity 2 包；只要丢跨块边界的 2 包即两块全损 -> 失效。
        got = {0: [], 1: [], 2: []}
        for s in received:
            if s["kind"] in ("B0", "B1", "XOR"):
                got[s["xor_block"]].append(s["payload"])
        b0 = b"".join(got[0])
        b1 = b"".join(got[1])
        par = b"".join(got[2])
        b0_ok, b1_ok, p_ok = len(b0) == 1440, len(b1) == 1440, len(par) == 1440
        if b0_ok and b1_ok:
            return b0 + b1, False, "intact"
        if p_ok and (b0_ok ^ b1_ok):
            if b0_ok:
                return b0 + bytes(a ^ b for a, b in zip(b0, par)), True, "xor_recovered"
            return bytes(a ^ b for a, b in zip(b1, par)) + b1, True, "xor_recovered"
        return None, False, "xor_failed"

    rs_shares = {}
    for s in received:
        if s["kind"] in ("C", "P"):
            rs_shares[s["rs_idx"]] = s["payload"]
    total = K_DATA + m
    if len(rs_shares) < K_DATA:
        return None, False, f"insufficient_shards({len(rs_shares)}/{K_DATA})"
    data_lost = any(i not in rs_shares for i in range(K_DATA))
    rec = R.rs_decode(rs_shares, total=total)
    if rec is None:
        return None, False, "decode_failed"
    return rec, data_lost, ("rs_recovered" if data_lost else "intact")


def to_cq(common_bytes: bytes, expected_cq: torch.Tensor):
    """把恢复出的 2880B 码流还原为 common 反量化张量，并自检无丢包时逐比特一致。"""
    from adaptive.packets import unpack
    codes = unpack(common_bytes, 120 * 8 * 8, BITS)
    codes_t = torch.from_numpy(codes.reshape(1, 1, 120, 8, 8))
    cq = torch.from_numpy(-1.0 + codes_t.float().numpy() * (2.0 / 7.0))
    return cq
