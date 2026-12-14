"""四种自适应保护控制器（r2 sub1）——严格因果、共用滑窗观测。

Arm1_Fixed_RS2       : 固定 m=2（强基线）
Arm2_Old_Threshold   : 上一轮简单阈值切档
Arm3_Hysteresis_FastDecay : 快升慢判 + 连续 2 GOP <1% 快速回落
Arm4_Expected_Utility : 期望效用最大化（核心创新）

Arm4 在 reference+sample 上标定 Expected_PSNR(n_enh) 与 BlackScreen_Penalty，
参数冻结后到 Johnny/FourPeople 验证。P_recover(m,p,b) 用 RS(4,4+m) 在
给定稳态丢包率/突发长度下的蒙特卡洛恢复概率估计（只依赖 p/b，非网络 seed）。
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

M_VALUES = (0, 1, 2, 3, 4)
K_DATA = 4

# ---- 冻结标定（来自 reference+sample，best_layering_config per_gop_energy|tiers4）----
# per_gop_energy 顺序、30 通道/720B 增强片；k = min(144, n_slots*30)
TRAIN_TIER_PSNR = {
    0: {"reference": 19.2115, "sample": 17.4331},
    36: {"reference": 19.6993, "sample": 18.9000},
    72: {"reference": 20.3816, "sample": 20.0412},
    144: {"reference": 21.2761, "sample": 22.1401},
}
_KS = sorted(TRAIN_TIER_PSNR)
TRAIN_PSNR_BY_K = {k: float(np.mean(list(TRAIN_TIER_PSNR[k].values()))) for k in _KS}


def expected_psnr_by_k(k: int) -> float:
    """training 视频平均 PSNR-vs-k 分段线性插值（冻结标定，不用留出视频）。"""
    k = max(0, min(144, int(k)))
    if k in TRAIN_PSNR_BY_K:
        return TRAIN_PSNR_BY_K[k]
    for lo, hi in zip(_KS[:-1], _KS[1:]):
        if lo <= k <= hi:
            w = (k - lo) / (hi - lo)
            return TRAIN_PSNR_BY_K[lo] * (1 - w) + TRAIN_PSNR_BY_K[hi] * w
    return TRAIN_PSNR_BY_K[_KS[-1]]


def expected_psnr_for_m(m: int, budget: int) -> float:
    n_slots = max(0, budget - K_DATA - m)
    return expected_psnr_by_k(min(144, n_slots * 30))


def black_screen_penalty_db(gop_tensors) -> float:
    """从 reference+sample 真值帧计算全黑输出的 PSNR（冻结的 BlackScreen_Penalty）。
    gop_tensors: list[Tensor[1,4,3,256,256]]；返回 dB 均值。"""
    vals = []
    for gop in gop_tensors:
        for t in range(gop.shape[1]):
            ref = gop[0, t]
            vals.append(float((-10.0 * ref.square().mean().clamp_min(1e-12).log10()).item()))
    return float(np.mean(vals))


def loss_state(window) -> tuple[float, float]:
    """滑窗 p_hat 与平均突发长度（连续 1 游程均值）。"""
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
    burst = float(np.mean(runs)) if runs else 1.0
    return p_hat, burst


def cap_m(budget: int) -> int:
    """至少留 1 个增强槽；m<=4。"""
    return max(0, min(4, budget - K_DATA - 1))


# ---------------- Arm1 / Arm2 ----------------
def choose_fixed_m2(window, budget: int, state: dict, **kw) -> dict:
    return dict(m=min(2, cap_m(budget)), p_hat=None, burst_hat=None,
                note="fixed RS(4,6)")


def choose_old_threshold(window, budget: int, state: dict, **kw) -> dict:
    p, b = loss_state(window)
    if p < 0.02:
        m = 0
    elif p < 0.08:
        m = 1 if b <= 2.0 else 2
    else:
        m = 3 if b <= 4.0 else 4
    return dict(m=min(m, cap_m(budget)), m_raw=m,
                p_hat=round(p, 5), burst_hat=round(b, 3), note="old_threshold")


# ---------------- Arm3：快升慢判 + 快速回落 ----------------
def choose_hysteresis_fast_decay(window, budget: int, state: dict, **kw) -> dict:
    """快升：当前观测 GOP p>=2% 立即升档；慢判：1%~2% 保持；
    快速回落：连续 2 个 GOP 观测 p<1% 立即回落 m=0。
    state 需含 prev_m, clean_streak（跨 GOP 持久）。"""
    p, b = loss_state(window)
    prev_m = int(state.get("prev_m", 0))
    clean = int(state.get("clean_streak", 2))
    if p >= 0.02:
        if p < 0.08:
            m = 2
        elif p < 0.15:
            m = 3
        else:
            m = 4
        # 突发长 >=5 且丢包显著时再加一档（快升）
        if b >= 5.0 and p >= 0.10:
            m = max(m, 4)
        clean = 0
        note = "fast_rise"
    elif p < 0.01:
        clean += 1
        m = 0 if clean >= 2 else prev_m
        note = "fast_decay" if m == 0 else "hold_clean"
    else:
        m = prev_m
        note = "slow_judge"
    m = min(m, cap_m(budget))
    state["prev_m"] = m
    # clean_streak 只在观测到丢包(p>=2%)时清零；不得因 m>0 清零，
    # 否则风暴后永远凑不满连续 2 个干净 GOP，快速回落失效。
    state["clean_streak"] = clean
    return dict(m=m, m_raw=m, p_hat=round(p, 5), burst_hat=round(b, 3),
                clean_streak=clean, note=note)


# ---------------- Arm4：期望效用 ----------------
_MC_RNG = np.random.default_rng(20261211)   # 仅用于 P_recover 数值积分，非模型/轨迹 seed
_MC_N = 1024


def _mc_ge(n: int, p: float, burst: int, length: int) -> np.ndarray:
    """向量化 GE，(n,length) uint8。p<=0 全零。"""
    out = np.zeros((n, length), dtype=np.uint8)
    if p <= 0 or burst <= 0:
        return out
    p_stay, p_enter = _ge_params(p, burst)
    state = (_MC_RNG.random(n) < p).astype(np.uint8)
    for i in range(length):
        out[:, i] = state
        r = _MC_RNG.random(n)
        # Bad->Bad 概率 p_stay（r<p_stay 留在 Bad）；Good->Bad 概率 p_enter
        state = np.where(state == 1, (r < p_stay).astype(np.uint8),
                         (r < p_enter).astype(np.uint8))
    return out


def _ge_params(pi: float, burst: int):
    p_stay = 1.0 - 1.0 / burst
    p_enter = pi * (1.0 - p_stay) / (1.0 - pi) if pi < 1 else 1.0
    return p_stay, p_enter


def p_recover(m: int, p: float, burst: float, budget: int) -> float:
    """RS(4,4+m) 在 (p,burst) 下的恢复概率。
    布局：C0..C3 位于交错位 [0,2,4,6]，校验片位于 [8,8+m)；
    任一 4+m 片中丢失 <=m 片即恢复成功。"""
    if m == 0 and p <= 0:
        return 1.0
    bs = max(1, int(round(burst)))
    loss = _mc_ge(_MC_N, float(p), bs, budget)
    rs_pos = [0, 2, 4, 6] + list(range(8, 8 + m))
    lost = loss[:, rs_pos].sum(axis=1)
    return float((lost <= m).mean())


def choose_expected_utility(window, budget: int, state: dict,
                            black_penalty: float, **kw) -> dict:
    """Score(m)=P_rec(m,p,b)*E[PSNR(budget-m)]+(1-P_rec)*BlackScreen_Penalty。
    在候选 m 上取 argmax；同分优先小 m（避免无丢包白买冗余）。"""
    p, b = loss_state(window)
    cap = cap_m(budget)
    scores, probs = {}, {}
    for m in M_VALUES:
        if m > cap:
            continue
        pr = p_recover(m, p, b, budget)
        good = expected_psnr_for_m(m, budget)
        scores[m] = pr * good + (1.0 - pr) * black_penalty - 1e-6 * m
        probs[m] = pr
    m = max(scores, key=lambda x: scores[x])
    return dict(m=m, m_raw=m, p_hat=round(p, 5), burst_hat=round(b, 3),
                p_recover={k: round(v, 4) for k, v in probs.items()},
                scores={k: round(v, 4) for k, v in scores.items()},
                black_penalty=round(black_penalty, 4), note="expected_utility")


CONTROLLERS = {
    "Arm1_Fixed_RS2": choose_fixed_m2,
    "Arm2_Old_Threshold": choose_old_threshold,
    "Arm3_Hysteresis_FastDecay": choose_hysteresis_fast_decay,
    "Arm4_Expected_Utility": choose_expected_utility,
}

if __name__ == "__main__":
    import json
    print(json.dumps(dict(
        expected_psnr_by_k={k: round(v, 4) for k, v in TRAIN_PSNR_BY_K.items()},
        expected_psnr_by_m={m: round(expected_psnr_for_m(m, 12), 4) for m in M_VALUES},
        p_recover_p0={m: round(p_recover(m, 0.0, 2, 12), 4) for m in M_VALUES},
        p_recover_p20_b6={m: round(p_recover(m, 0.20, 6, 12), 4) for m in M_VALUES},
    ), ensure_ascii=False, indent=2))
