"""子Agent1(r2)：4 条 36 GOP 长时变网络轨迹（6 秒 @24fps, 4 帧/GOP）。

- 循环拼接 3 GOP 特征缓存构造 36 GOP 连续帧序列（g % 3）；
- 每条轨迹 >=3 个不同信道随机种子，所有臂/控制器共用同一条 packet-level 丢包序列；
- GE 稳态率参数用 net_traces.gilbert_elliott_params（p_stay=1-1/L,
  q=pi*(1-p_stay)/(1-pi)），seed 只用于网络轨迹，绝不用于模型推理。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

OVN = Path("E:/PING_6G_AI_Codec_20261209/overnight_iter_20261210/scripts")
if str(OVN) not in sys.path:
    sys.path.insert(0, str(OVN))
from net_traces import gilbert_elliott_params  # noqa: E402

N_GOP = 36
BUDGET = 12                      # 12 个 720B 分片/GOP（与 sub3 LOSS_TRACK_BUDGET 一致）
GE_PROBE = 64                    # 会话建立期 RTCP 探测窗口（带外，不占媒体预算）
SEEDS = (910101, 910203, 910305)  # 每条轨迹 3 个独立信道种子

# 每条轨迹：GOP 分段 (起, 止, pi, burst)；burst=None 表示该段全程 0% 丢包
TRACE_SEGMENTS = {
    "T1_sunny_storm_sunny": [
        (0, 12, 0.00, None), (12, 24, 0.15, 4), (24, 36, 0.00, None)],
    "T2_slow_ramp": [
        (0, 6, 0.00, None), (6, 12, 0.05, 2), (12, 18, 0.15, 4),
        (18, 24, 0.20, 6), (24, 30, 0.05, 2), (30, 36, 0.00, None)],
    "T3_pulse_spike": [
        (0, 10, 0.00, None), (10, 13, 0.20, 6), (13, 24, 0.00, None),
        (24, 27, 0.20, 6), (27, 36, 0.00, None)],
    "T4_mid_sustained": [
        (0, 36, 0.10, "alt24")],   # 突发长度在 2/4 间交替（持续中度丢包）
}


def trace_desc(name: str) -> str:
    return {
        "T1_sunny_storm_sunny": "12 GOP 0% -> 12 GOP GE 15%(burst4) -> 12 GOP 0%",
        "T2_slow_ramp": "0%->5%(b2)->15%(b4)->20%(b6)->5%(b2)->0% (每 6 GOP 一段)",
        "T3_pulse_spike": "全程 0%，仅 GOP[10,13) 与 [24,27) 20%(burst6)，专测风暴后是否白买冗余",
        "T4_mid_sustained": "全程 10% GE，突发长度 2/4 交替",
    }[name]


def ge_params(pi: float, burst: int):
    """返回 (p_stay_bad, p_enter_bad)，稳态丢包率 pi、平均突发 burst。"""
    return gilbert_elliott_params(pi, burst)


def sample_ge(rng, n: int, pi: float, burst: int) -> np.ndarray:
    """标量 GE 突发丢包采样（0=收到,1=丢失）。pi=0 时全零。
    n 通常 <=64，逐包推进马尔可夫链，seed 唯一随机源。"""
    if pi <= 0 or burst <= 0:
        return np.zeros(n, dtype=np.uint8)
    p_stay, p_enter = ge_params(pi, burst)
    state = 1 if rng.random() < pi else 0   # 1=Bad(丢包)
    loss = np.empty((n,), dtype=np.uint8)
    for i in range(n):
        loss[i] = state
        r = rng.random()
        if state == 1:
            state = 0 if r > p_stay else 1
        else:
            state = 1 if r < p_enter else 0
    return loss


def build_loss_sequence(trace: str, seed: int) -> dict:
    """返回 dict(probe=64 bits, gop=[36 x 12 bits], per_gop_pi, per_gop_burst)。

    丢包链跨 GOP 连续推进（不在 GOP 边界重置状态），保证突发可跨越 GOP 边界，
    长时变轨迹的稳态丢包率更贴近目标；seed 唯一随机源，所有臂共用。
    """
    rng = np.random.default_rng(seed)
    segs = TRACE_SEGMENTS[trace]
    gop_bits, pi_list, burst_list = [], [], []
    # 会话建立期探测窗口：从轨迹首段的稳态分布采样，带外反馈，所有臂共用
    first_pi, first_burst = segs[0][2], segs[0][3]
    probe = sample_ge(rng, GE_PROBE, first_pi,
                      first_burst if isinstance(first_burst, int) else 2)

    state = 0  # 1=Bad; 跨 GOP 连续
    for (a, b, pi, burst) in segs:
        for g in range(a, b):
            bs = (2 if (g - a) % 2 == 0 else 4) if burst == "alt24" else burst
            pi_list.append(pi)
            burst_list.append(bs if bs else 2)
            bits = np.zeros(BUDGET, dtype=np.uint8)
            if pi <= 0:
                state = 0
            else:
                p_stay, p_enter = ge_params(pi, bs)
                for i in range(BUDGET):
                    bits[i] = state
                    r = rng.random()
                    state = (0 if r > p_stay else 1) if state else (1 if r < p_enter else 0)
            gop_bits.append(bits)
    assert len(gop_bits) == N_GOP
    return dict(probe=probe, gop=gop_bits, per_gop_pi=pi_list,
                per_gop_burst=burst_list, trace=trace, seed=seed)


def empirical_ge_check():
    """自检：长序列稳态丢包率应接近 pi。"""
    out = {}
    for pi, burst in ((0.05, 2), (0.10, 4), (0.15, 4), (0.20, 6)):
        rng = np.random.default_rng(20261211)
        seq = sample_ge(rng, 200000, pi, burst)
        out[f"pi{pi}_b{burst}"] = dict(target=pi, empirical=round(float(seq.mean()), 4))
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(empirical_ge_check(), indent=2))
    for t in TRACE_SEGMENTS:
        s = build_loss_sequence(t, SEEDS[0])
        print(t, "mean p=", round(float(np.concatenate(s["gop"]).mean()), 4),
              "pulse GOP p=", [round(float(x.mean()), 2) for x in s["gop"][8:16]])
