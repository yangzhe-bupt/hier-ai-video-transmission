"""r2 阶段A 子Agent1 交付：最优自适应保护控制器封装（供 B2 全栈联调）。

核心接口：
    from best_adaptive_v2 import choose_m, AdaptiveControllerV2, byte_allocation

    # 无状态：给定滑窗估计的丢包率/突发长度/预算 -> m
    m = choose_m(p_loss=0.15, burst_len=4, budget_packets=12)         # 默认 Arm4

    # 有状态：逐 GOP 喂入上一 GOP 的逐包丢包观测（bool/0-1 序列）
    ctrl = AdaptiveControllerV2(arm="Arm4_Expected_Utility", budget_packets=12)
    m, alloc = ctrl.update(last_gop_loss_bits=[0,1,0,...])
    # alloc: dict(common_shards=4, parity_shards=m, enhancement_slots=...,
    #            bytes_common=2880, bytes_fec=m*720, bytes_enh=..., wire_bytes=...)

口径（与 report.json 冻结标定一致，禁止改动）：
  - RS(4,4+m)，m∈{0..4}，每片 720B payload，逐包 wire 788B；
  - BlackScreen_Penalty = 4.6883 dB（reference+sample 全黑输出 PSNR 均值）；
  - E[PSNR(n_enh)] 取 per_gop_energy tier PSNR，30 通道/增强片，最多 144 通道；
  - P_recover 用 GE(p,burst) 蒙特卡洛估计；seed 仅用于该数值积分，不用于模型推理；
  - 缺失通道反量化后填中性 0.0；黑屏救回只记可解码性恢复；LPIPS=NA。
"""
from __future__ import annotations

from collections import deque

import numpy as np

K_DATA = 4
SHARD_BYTES = 720
APP_HEADER = 40
IP_UDP = 28
PACKET_WIRE = SHARD_BYTES + APP_HEADER + IP_UDP  # 788
M_VALUES = (0, 1, 2, 3, 4)

# ---- 冻结标定（来自 best_layering_config per_gop_energy|tiers4，reference+sample 平均）----
BLACK_PENALTY_DB = 4.6882851123809814
PSNR_BY_K = {0: 18.3223, 36: 19.2996, 72: 20.2114, 144: 21.7081}
_KS = sorted(PSNR_BY_K)

_MC_RNG = np.random.default_rng(20261211)
_MC_N = 1024


def expected_psnr_by_k(k: int) -> float:
    k = max(0, min(144, int(k)))
    if k in PSNR_BY_K:
        return PSNR_BY_K[k]
    for lo, hi in zip(_KS[:-1], _KS[1:]):
        if lo <= k <= hi:
            w = (k - lo) / (hi - lo)
            return PSNR_BY_K[lo] * (1 - w) + PSNR_BY_K[hi] * w
    return PSNR_BY_K[_KS[-1]]


def expected_psnr_for_m(m: int, budget: int) -> float:
    return expected_psnr_by_k(min(144, max(0, budget - K_DATA - m) * 30))


def loss_state(window) -> tuple[float, float]:
    bits = np.asarray(list(window), dtype=np.uint8)
    if bits.size == 0:
        return 0.0, 1.0
    p_hat = float(bits.mean())
    runs, cur = [], 0
    for b in bits.tolist():
        if b:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return p_hat, (float(np.mean(runs)) if runs else 1.0)


def cap_m(budget: int) -> int:
    return max(0, min(4, budget - K_DATA - 1))


def _ge_params(pi: float, burst: int):
    p_stay = 1.0 - 1.0 / burst
    return p_stay, pi * (1.0 - p_stay) / (1.0 - pi) if pi < 1 else 1.0


def p_recover(m: int, p_loss: float, burst_len: float, budget: int) -> float:
    """RS(4,4+m) 在 (p,burst) 下的恢复概率；布局 C@[0,2,4,6]+P@[8,8+m)。"""
    if p_loss <= 0:
        return 1.0
    p, b = float(p_loss), max(1, int(round(burst_len)))
    p_stay, p_enter = _ge_params(p, b)
    n = _MC_N
    out = np.zeros((n, budget), dtype=np.uint8)
    state = (_MC_RNG.random(n) < p).astype(np.uint8)
    for i in range(budget):
        out[:, i] = state
        r = _MC_RNG.random(n)
        state = np.where(state == 1, (r < p_stay).astype(np.uint8),
                         (r < p_enter).astype(np.uint8))
    pos = [0, 2, 4, 6] + list(range(8, 8 + m))
    return float((out[:, pos].sum(axis=1) <= m).mean())


def choose_m(p_loss: float | None = None, burst_len: float | None = None,
             budget_packets: int = 12, arm: str = "Arm4_Expected_Utility",
             window=None, state: dict | None = None,
             black_penalty_db: float = BLACK_PENALTY_DB) -> int:
    """无状态推荐入口：输入滑窗 p_loss/burst_len/预算，输出 m。

    p_loss/burst_len 若为 None，则由 window（逐包 0/1 序列）在线估计。
    arm 可切换四臂（默认 Arm4 为冻最优控制器）。
    """
    state = state if state is not None else {}
    if window is not None:
        p_loss, burst_len = loss_state(window)
    p_loss = 0.0 if p_loss is None else float(p_loss)
    burst_len = 1.0 if burst_len is None else float(burst_len)
    cap = cap_m(budget_packets)

    if arm == "Arm1_Fixed_RS2":
        return min(2, cap)
    if arm == "Arm2_Old_Threshold":
        m = 0 if p_loss < 0.02 else (1 if burst_len <= 2 else 2) if p_loss < 0.08 else (
            3 if burst_len <= 4 else 4)
        return min(m, cap)
    if arm == "Arm3_Hysteresis_FastDecay":
        prev_m = int(state.get("prev_m", 0))
        clean = int(state.get("clean_streak", 2))
        if p_loss >= 0.02:
            m = 2 if p_loss < 0.08 else (3 if p_loss < 0.15 else 4)
            if burst_len >= 5 and p_loss >= 0.10:
                m = max(m, 4)
            clean = 0
        elif p_loss < 0.01:
            clean += 1
            m = 0 if clean >= 2 else prev_m
        else:
            m = prev_m
        m = min(m, cap)
        state["prev_m"] = m
        # clean_streak 只在观测到丢包(p>=2%)时清零，保证风暴后 2 个干净 GOP 可快速回落
        state["clean_streak"] = clean
        return m
    if arm != "Arm4_Expected_Utility":
        raise ValueError(f"unknown arm: {arm}")

    best_m, best_score = 0, -1e18
    for m in M_VALUES:
        if m > cap:
            continue
        pr = p_recover(m, p_loss, burst_len, budget_packets)
        score = (pr * expected_psnr_for_m(m, budget_packets)
                 + (1.0 - pr) * black_penalty_db - 1e-6 * m)
        if score > best_score:
            best_m, best_score = m, score
    return best_m


def byte_allocation(m: int, budget_packets: int = 12) -> dict:
    n_enh = max(0, budget_packets - K_DATA - m)
    return dict(
        common_shards=K_DATA, parity_shards=int(m), enhancement_slots=n_enh,
        bytes_common=K_DATA * SHARD_BYTES, bytes_fec=int(m) * SHARD_BYTES,
        bytes_enh=n_enh * SHARD_BYTES,
        bytes_pad=0, header_bytes=budget_packets * APP_HEADER,
        ip_udp_bytes=budget_packets * IP_UDP,
        wire_bytes=budget_packets * PACKET_WIRE,
        note="等实发字节；m 增加等价于增强槽等量减少，spread 恒 0",
    )


class AdaptiveControllerV2:
    """有状态封装：每 GOP 调用 update(last_gop_loss_bits) 得到 (m, alloc)。"""

    def __init__(self, arm: str = "Arm4_Expected_Utility", budget_packets: int = 12,
                 window_gops: int = 2, black_penalty_db: float = BLACK_PENALTY_DB):
        if arm not in ("Arm1_Fixed_RS2", "Arm2_Old_Threshold",
                       "Arm3_Hysteresis_FastDecay", "Arm4_Expected_Utility"):
            raise ValueError(arm)
        self.arm = arm
        self.budget = int(budget_packets)
        self.window = deque(maxlen=window_gops * self.budget)
        self.state: dict = {}
        self.black_penalty_db = float(black_penalty_db)
        self.history: list[int] = []

    def seed_probe(self, bits):
        """会话建立期 RTCP 探测窗口（带外，不占媒体预算）。"""
        self.window.extend([int(x) for x in bits])

    def update(self, last_gop_loss_bits=None):
        if last_gop_loss_bits is not None:
            self.window.extend([int(x) for x in last_gop_loss_bits])
        m = choose_m(window=self.window, budget_packets=self.budget, arm=self.arm,
                     state=self.state, black_penalty_db=self.black_penalty_db)
        self.history.append(m)
        return m, byte_allocation(m, self.budget)


if __name__ == "__main__":
    import json
    out = dict(
        black_penalty_db=BLACK_PENALTY_DB,
        expected_psnr_by_m={str(m): round(expected_psnr_for_m(m, 12), 4) for m in M_VALUES},
        p_recover_by_case={
            f"p{p}_b{b}": {str(m): round(p_recover(m, p, b, 12), 4) for m in M_VALUES}
            for p, b in ((0.0, 2), (0.05, 2), (0.15, 4), (0.20, 6))},
        decisions=[dict(arm=a, m=choose_m(p_loss=p, burst_len=b, arm=a))
                   for a in ("Arm1_Fixed_RS2", "Arm2_Old_Threshold",
                             "Arm3_Hysteresis_FastDecay", "Arm4_Expected_Utility")
                   for p, b in ((0.0, 2), (0.05, 2), (0.15, 4), (0.20, 6))],
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
