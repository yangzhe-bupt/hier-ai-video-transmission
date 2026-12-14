# -*- coding: utf-8 -*-
"""第四轮：固化 75 GOP 三幕 GE 丢包轨迹（seed=910101）。

分段（用户指定）：GOP 0-24 = 0% 丢包；25-49 = 20% 丢包 + 突发长度 4；50-74 = 0% 丢包。
为 budget=8 与 budget=9 各自生成 75×budget 逐包丢包矩阵，并生成 per-GOP 反向反馈丢包位
（用同一当前 pi 决定回传包是否到达）。三份矩阵写入 r4_common 加载的 JSON。

严格公平：同一 budget 下 Mode_A/B/C 逐包共用同一 loss 矩阵与同一 feedback_drop 序列。
seed 只用于网络轨迹（模型确定性推理，seed 非变异维度）。
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SEED = 910101
N_GOP = 75
BURST = 4
PI_MID = 0.20
SEGMENTS = [(0, 25, 0.0), (25, 50, PI_MID), (50, 75, 0.0)]


def ge_params(pi, burst):
    p_stay = 1.0 - 1.0 / burst
    p_enter = pi * (1.0 - p_stay) / (1.0 - pi) if pi < 1 else 1.0
    return p_stay, p_enter


def seg_pi(i: int) -> float:
    for a, b, pi in SEGMENTS:
        if a <= i < b:
            return pi
    return 0.0


def sample_ge_budget(rng, budget, pi, burst):
    """单 GOP：逐包 GE 状态序列（长度 budget）。"""
    if pi <= 0:
        return np.zeros(budget, dtype=np.uint8)
    p_stay, p_enter = ge_params(pi, burst)
    out = np.zeros(budget, dtype=np.uint8)
    state = 1 if rng.random() < pi else 0
    for j in range(budget):
        out[j] = state
        r = rng.random()
        state = 1 if (state and r < p_stay) or ((not state) and r < p_enter) else 0
    return out


def build(budget: int):
    # 视频丢包：独立 RNG 流，固定 seed
    rng_v = np.random.default_rng(SEED + budget)
    mat = np.zeros((N_GOP, budget), dtype=np.uint8)
    for i in range(N_GOP):
        mat[i] = sample_ge_budget(rng_v, budget, seg_pi(i), BURST)
    # 反向反馈丢包：独立 RNG 流（避免与视频流相关性），用当前 pi 决定回传包是否到达
    rng_f = np.random.default_rng(SEED + 7000 + budget)
    fb_drop = np.zeros(N_GOP, dtype=np.uint8)
    for i in range(N_GOP):
        pi = seg_pi(i)
        fb_drop[i] = 1 if (pi > 0 and rng_f.random() < pi) else 0
    return mat, fb_drop


def main():
    summary = {}
    for budget in (8, 9):
        mat, fb_drop = build(budget)
        d = dict(
            seed=SEED, budget=budget, n_gop=N_GOP, burst=BURST, pi_mid=PI_MID,
            segments=[dict(start=a, end=b, pi=pi) for a, b, pi in SEGMENTS],
            matrix=mat.astype(int).tolist(),
            feedback_drop=fb_drop.astype(int).tolist(),
        )
        p = EXP / f"loss_trace_b{budget}.json"
        p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        storm = slice(25, 50)
        summary[f"b{budget}"] = dict(
            file=str(p),
            total_pkt=int(mat.sum()),
            storm_pkt=int(mat[storm].sum()),
            storm_loss_rate=round(float(mat[storm].mean()), 4),
            sunny_pkt=int(mat[:25].sum()),
            recovery_pkt=int(mat[50:].sum()),
            feedback_drop_total=int(fb_drop.sum()),
            feedback_drop_storm=int(fb_drop[storm].sum()),
        )
        print(f"[TRACE] budget={budget} storm_loss_rate={summary[f'b{budget}']['storm_loss_rate']} "
              f"fb_drop={summary[f'b{budget}']['feedback_drop_total']}")
    meta = EXP / "trace_meta.json"
    meta.write_text(json.dumps(dict(seed=SEED, summary=summary), ensure_ascii=False, indent=2), encoding="utf-8")
    print("[TRACE] written loss_trace_b8.json / loss_trace_b9.json / trace_meta.json")


if __name__ == "__main__":
    main()
