"""Phase 2 标准动态网络轨迹库（固定 seed，多策略严格同轨迹成对）。

- Gilbert-Elliott 突发丢包：2 状态马尔可夫链（Good/Bad），稳态丢包率 pi_B、
  平均突发长度 L_B（连续 Bad 的平均包数）。转换概率：
      p_GB = 1/L_B                       (Bad 结束概率)
      p_BG = p_GB * (1-pi_B)/pi_B        (由稳态 pi_B = p_GB/(p_GB+p_BG))
- 带宽轨迹：阶跃 / 锯齿，覆盖用户指定速率区间。
- 所有随机性只用 numpy default_rng(seed)，seed 仅用于网络轨迹，绝不用于模型推理（METH-01）。
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np


def gilbert_elliott_params(pi_b, burst_len):
    """返回 (p_stay_bad, p_enter_bad)。
    - 平均突发长度 L_B => Bad 停留概率 p_stay = 1 - 1/L_B。
    - 稳态 pi_b = q/(q + (1-p_stay)) => q = pi_b*(1-p_stay)/(1-pi_b)。
    """
    p_stay_bad = 1.0 - 1.0 / burst_len
    p_enter_bad = pi_b * (1.0 - p_stay_bad) / (1.0 - pi_b)
    return p_stay_bad, p_enter_bad


def sample_ge_loss(rng, n, pi_b, burst_len):
    """生成 n 个包的丢包序列（0=收到,1=丢失），稳态丢包率 pi_b、平均突发 burst_len。"""
    p_stay, p_enter = gilbert_elliott_params(pi_b, burst_len)
    loss = np.zeros(n, dtype=np.uint8)
    state = 1 if rng.random() < pi_b else 0  # 1=Bad(丢包)
    for i in range(n):
        loss[i] = state
        if state == 1:
            if rng.random() > p_stay:
                state = 0
        else:
            if rng.random() < p_enter:
                state = 1
    return loss


def step_trace(segments):
    """segments: list of (duration_ms, bps) -> list of dict(start_ms,end_ms,bps)."""
    out = []
    t = 0
    for dur, bps in segments:
        out.append(dict(start_ms=t, end_ms=t + dur, bps=bps))
        t += dur
    return out


def sawtooth_trace(t_total_ms, bps_high, bps_low, cycles, steps_per_cycle):
    """锯齿：每周期从 high 线性降到 low，再跳回 high（用于带宽波动压力）。"""
    out = []
    dur = t_total_ms / (cycles * steps_per_cycle)
    t = 0
    for c in range(cycles):
        for s in range(steps_per_cycle):
            frac = s / steps_per_cycle
            bps = bps_high - (bps_high - bps_low) * frac
            out.append(dict(start_ms=t, end_ms=t + dur, bps=bps))
            t += dur
    return out


def build_trace_library(seed=20261210):
    """返回 dict[name] = dict(kind, phases, loss_seed, loss_seq_len, desc)。

    丢包序列按包索引生成；不同臂共用同一 seed 与同一序列长度，保证严格成对。
    """
    lib = {}
    # 突发丢包：3 稳态丢包率 × 3 突发长度
    for pi_b in (0.05, 0.10, 0.20):
        for burst in (2, 4, 8):
            name = f"ge_pi{int(pi_b*100)}_b{burst}"
            lib[name] = dict(kind="loss", pi_b=pi_b, burst=burst,
                             seed=seed + hash(name) % 100000,
                             desc=f"Gilbert-Elliott loss pi={pi_b} burst={burst}")
    # 带宽阶跃：600->300->150->600 kbps 与 1.2->0.4->0.25->1.2 Mbps
    lib["bw_step_600_300_150_600"] = dict(
        kind="bandwidth",
        phases=step_trace([(2000, 600000), (2000, 300000), (2000, 150000), (2000, 600000)]),
        desc="600->300->150->600 kbps steps")
    lib["bw_step_1200_400_250_1200"] = dict(
        kind="bandwidth",
        phases=step_trace([(2000, 1200000), (2000, 400000), (2000, 250000), (2000, 1200000)]),
        desc="1.2->0.4->0.25->1.2 Mbps steps")
    # 锯齿：0.25<->1.2 Mbps
    lib["bw_saw_250_1200"] = dict(
        kind="bandwidth",
        phases=sawtooth_trace(8000, 1200000, 250000, 2, 8),
        desc="0.25<->1.2 Mbps sawtooth")
    return lib


def capacity_at(phases, t_ms):
    for p in phases:
        if p["start_ms"] <= t_ms < p["end_ms"]:
            return p["bps"]
    return phases[-1]["bps"] if phases else 0


if __name__ == "__main__":
    lib = build_trace_library()
    for name, spec in lib.items():
        print(name, spec["kind"], spec.get("desc"))
    # 自检 GE 稳态丢包率近似
    rng = np.random.default_rng(20261210)
    seq = sample_ge_loss(rng, 200000, 0.10, 4)
    print("GE empirical loss rate for pi=0.10:", round(float(seq.mean()), 4))
