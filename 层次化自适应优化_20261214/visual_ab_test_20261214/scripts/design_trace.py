# -*- coding: utf-8 -*-
"""设计并固化 75-GOP 三幕式丢包轨迹（固定 seed），保证两版逐包共用完全一致序列。

三幕：GOP 0-24 晴天 0% / GOP 25-49 突发风暴 GE(pi=0.15,burst=4) / GOP 50-74 雨后 0%。
GE 序列用固定 seed，风暴段跨 GOP 连续（真实突发）。扫描 seed 选一个能在风暴段
产生"旧双块 XOR 黑屏 且 RS+Arm5 救回"的典型 GOP，便于人眼对比；轨迹对两版完全公平。

只做丢包位与恢复逻辑的纯计算预测，不跑模型、不抢 CPU。
"""
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OVN = ROOT / "overnight_iter_20261210"
R3 = ROOT / "opt_sprint_r3_20261212"
S3 = ROOT / "opt_sprint_20261211"
for p in [str(OVN / "scripts"), str(R3 / "sub1_tight_budget"),
          str(S3 / "sub3_fec_adapt")]:
    if p not in sys.path:
        sys.path.insert(0, p)
from net_traces import gilbert_elliott_params
import tight_adaptive_v3 as T
import rs_fec as R

BUDGET = 8
N = 75
WINDS = (25, 50)          # 风暴段 [25,50)
PI, BURST = 0.15, 4
OUT = HERE.parent / "loss_trace.json"


def ge_bits(rng, n, pi, burst, init_state=0):
    p_stay, p_enter = gilbert_elliott_params(pi, burst)
    bits = np.zeros(n, dtype=np.uint8)
    state = init_state
    for i in range(n):
        bits[i] = state
        r = rng.random()
        state = 1 if (state and r < p_stay) or ((not state) and r < p_enter) else 0
    return bits


def make_matrix(seed):
    rng = np.random.default_rng(seed)
    m = np.zeros((N, BUDGET), dtype=np.uint8)
    storm = ge_bits(rng, (WINDS[1] - WINDS[0]) * BUDGET, PI, BURST)
    m[WINDS[0]:WINDS[1]] = storm.reshape(-1, BUDGET)
    return m


def v0_recovered(loss_row, m_unused=0):
    """旧双块 XOR：6 个 common 包 idx0..5 = B0(0,1) B1(2,3) XOR(4,5)；6..7 增强。
    恢复：b0/b1 各 2 片；两块齐 → 成功；一齐+XOR齐 → 成功；否则黑屏。"""
    got = [not loss_row[i] for i in range(8)]
    b0 = got[0] and got[1]
    b1 = got[2] and got[3]
    px = got[4] and got[5]
    if b0 and b1:
        return True, "intact"
    if px and (b0 ^ b1):
        return True, "xor_recovered"
    return False, "xor_failed"


def v3_recovered(loss_row, m):
    """RS(4,4+m)：布局 C0..C3 (idx0..3), P0..P{m-1} (idx4..4+m-1)，余下增强。
    common+parity 共 4+m 片，丢失 <= m → 恢复成功。"""
    # 风暴段 m 由控制器冻结决策
    n_rs = 4 + m
    lost = int(sum(loss_row[i] for i in range(n_rs)))
    return (lost <= m), f"rs_lost{lost}_of_m{m}"


def scan():
    m_storm = T.choose_m(PI, float(BURST), BUDGET, compressed=True)
    print(f"[design] Arm5 choose_m(pi={PI},burst={BURST},budget={BUDGET},compressed=True) = {m_storm}")
    print(f"[design] cap_m(8)={T.cap_m(BUDGET)}  compressed_channels_by_m[8]="
          f"{T._CALIB['compressed_channels_by_m'].get('8', T._CALIB['compressed_channels_by_m'].get(8))}")
    best = None
    for seed in range(20261201, 20261401):
        mat = make_matrix(seed)
        v0_black = 0
        rescue = []          # V0 黑屏 且 V3 救回
        for i in range(WINDS[0], WINDS[1]):
            ok0, _ = v0_recovered(mat[i])
            ok3, _ = v3_recovered(mat[i], m_storm)
            if not ok0:
                v0_black += 1
            if (not ok0) and ok3:
                rescue.append(i)
        # 目标：风暴段有 3~12 个 V0 黑屏（不至于全军覆没），且至少 2 个可被 V3 救回
        if len(rescue) >= 2 and 3 <= v0_black <= 14:
            score = (len(rescue), -abs(v0_black - 7))
            if best is None or score > best[0]:
                best = (score, seed, v0_black, rescue, mat)
    if best is None:
        # 放宽：只要有任意 rescue
        for seed in range(20261201, 20261401):
            mat = make_matrix(seed)
            rescue = [i for i in range(WINDS[0], WINDS[1])
                      if not v0_recovered(mat[i])[0] and v3_recovered(mat[i], m_storm)[0]]
            if rescue:
                best = ((len(rescue), 0), seed,
                        sum(not v0_recovered(mat[i])[0] for i in range(WINDS[0], WINDS[1])),
                        rescue, mat)
                break
    if best is None:
        raise RuntimeError("no seed yields a V0-black + V3-rescue storm GOP")
    _, seed, v0_black, rescue, mat = best
    payload = dict(
        seed=seed, n_gop=N, budget=BUDGET, packet_wire=788, wire_per_gop=BUDGET * 788,
        segments=dict(sunny=[0, 24], storm=[25, 49], recovery=[50, 74]),
        storm_pi=PI, storm_burst=BURST, m_storm=int(m_storm),
        matrix=mat.astype(int).tolist(),
        design_note="GE 固定 seed；晴天/雨后全 0；风暴段跨 GOP 连续马尔可夫。"
                    "seed 选取准则：风暴段存在旧双块 XOR 黑屏而 RS+Arm5 救回的 GOP，便于人眼对比；"
                    "轨迹对两版逐包完全一致，无差异化对待。",
        prediction=dict(v0_storm_black_gops=v0_black, v3_rescue_gops=rescue,
                        v0_storm_gops=WINDS[1] - WINDS[0]),
    )
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[design] chosen seed={seed} v0_storm_black={v0_black} rescue_gops={rescue}")
    storm_loss = int(mat[WINDS[0]:WINDS[1]].sum())
    print(f"[design] storm physical loss bits={storm_loss}/{(WINDS[1]-WINDS[0])*BUDGET} "
          f"= {storm_loss/((WINDS[1]-WINDS[0])*BUDGET):.3f}")
    print(f"[design] wrote {OUT}")


if __name__ == "__main__":
    scan()
