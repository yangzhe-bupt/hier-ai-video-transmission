"""r3 子Agent1：紧预算（7/8/9 包/GOP）五臂公平对抗的自适应控制器封装（供主控 B2 联调）。

对外接口
--------
  choose_m(p_loss, burst_len, budget) -> int
      无状态推荐：滑窗稳态丢包率 p_loss、平均突发长度 burst_len、预算 budget（包/GOP）
      -> 期望效用最大化的 RS 冗余片数 m。
  byte_allocation(m, budget) -> dict
      返回等实发字节配比（common/parity/enhancement 槽数、wire 字节等）。
  AdaptiveControllerV3(budget=..., use_compressed_channels=False)
      有状态控制器：update(last_gop_loss_bits) -> (m, alloc)。
      支持按 budget 与压缩后的可用通道数调整期望 PSNR 表。

口径（冻结，详见同目录 report.json / calibration.json）
------------------------------------------------------
  - 包口径：每包 720B payload + 40B 应用头 + 28B IP/UDP = 788B wire；
    budget 包/GOP，0 多余填充槽，总 wire = budget*788，五臂 spread 恒为 0。
  - RS：common 2880B 切 4×720B 数据片，RS(4,4+m)，m∈{0..cap}，
    cap = min(4, budget-4-1)（至少留 1 个增强槽）。
  - 布局（与 fec_pipeline.build_layout 一致）：
    数据片 C@[0,2,4,6]，校验片 P@[parity_start, parity_start+m)，
    parity_start = 4 + min(4, budget-4-m)；增强片按能量序交错/尾随。
  - 标定：训练集 reference+sample，per_gop_energy 4 档 tier PSNR（k=0/36/72/144）
    分段线性插值 -> E[PSNR(k)]；k = (budget-4-m)*30 封顶 144。
    BlackScreen_Penalty = 训练集全黑输出 vs 真值帧 PSNR 均值。
    P_recover 用 GE(p,burst) 蒙特卡洛，seed 只用于数值积分，不用于模型推理。
  - 缺失通道反量化后填中性 0.0（不是量化码 0=-1）；黑屏救回只记可解码性；
    LPIPS=NA；Model A 3bit，不与 6bit 混用。
  - 压缩臂 Arm5：增强层压缩后可用通道数 k5(m) 由真实压缩码流长度决定，
    可在 configure(..., compressed_channels_by_m=...) 注入，使期望效用按压缩通道数重算。
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

K_DATA = 4
SHARD_BYTES = 720
APP_HEADER = 40
IP_UDP = 28
PACKET_WIRE = SHARD_BYTES + APP_HEADER + IP_UDP  # 788
M_VALUES = (0, 1, 2, 3, 4)
TIER_KS = (0, 36, 72, 144)
SCHEME = "TemporalDelta_U8_Zstd"

# 默认冻结值（r2 12 包口径，会被同目录 calibration.json 覆盖）
DEFAULT_BLACK_PENALTY_DB = 4.6882851123809814
DEFAULT_TIER_PSNR = {0: 18.3223, 36: 19.2996, 72: 20.2114, 144: 21.7081}

_CALIB: dict = {
    "black_penalty_db": DEFAULT_BLACK_PENALTY_DB,
    "tier_psnr": dict(DEFAULT_TIER_PSNR),
    "expected_psnr_by_m": {},   # {budget: {m: psnr}} 冻结查表
    "compressed_channels_by_m": {},  # {budget: {m: k}} Arm5 压缩后通道数（可选）
}

_MC_RNG = np.random.default_rng(20261211)
_MC_N = 1024


def _autoload() -> None:
    p = Path(__file__).resolve().parent / "calibration.json"
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if "black_penalty_db" in d:
                _CALIB["black_penalty_db"] = float(d["black_penalty_db"])
            if "tier_psnr" in d:
                _CALIB["tier_psnr"] = {int(k): float(v) for k, v in d["tier_psnr"].items()}
            e = d.get("expected_psnr_by_m", {})
            if e:
                _CALIB["expected_psnr_by_m"] = {
                    int(b): {int(m): float(v) for m, v in tab.items()} for b, tab in e.items()}
            c = d.get("compressed_channels_by_m", {})
            if c:
                _CALIB["compressed_channels_by_m"] = {
                    int(b): {int(m): int(v) for m, v in tab.items()} for b, tab in c.items()}
        except Exception:
            pass


_autoload()


def configure(black_penalty_db: float | None = None, tier_psnr: dict | None = None,
              expected_psnr_by_m: dict | None = None,
              compressed_channels_by_m: dict | None = None) -> None:
    """注入冻结标定（实验脚本标定后调用；B2 联调通常自动从 calibration.json 读取）。"""
    if black_penalty_db is not None:
        _CALIB["black_penalty_db"] = float(black_penalty_db)
    if tier_psnr is not None:
        _CALIB["tier_psnr"] = {int(k): float(v) for k, v in tier_psnr.items()}
    if expected_psnr_by_m is not None:
        _CALIB["expected_psnr_by_m"] = {
            int(b): {int(m): float(v) for m, v in t.items()} for b, t in expected_psnr_by_m.items()}
    if compressed_channels_by_m is not None:
        _CALIB["compressed_channels_by_m"] = {
            int(b): {int(m): int(v) for m, v in t.items()} for b, t in compressed_channels_by_m.items()}


def cap_m(budget: int) -> int:
    """至少留 1 个增强槽，m 上限 min(4, budget-4-1)。"""
    return max(0, min(4, int(budget) - K_DATA - 1))


def parity_start(m: int, budget: int) -> int:
    """校验片在发送序列中的起始下标（与 fec_pipeline.build_layout 一致）。"""
    return K_DATA + min(4, max(0, int(budget) - K_DATA - int(m)))


def common_positions(m: int, budget: int) -> list[int]:
    """4 个 common 数据片在发送序列中的下标（严格对齐 fec_pipeline.build_layout）。

    build_layout 循环：for j in 0..3: 发 C_j；若 j < n_enh 再发一个增强片。
    故 C_j 的下标 = j + min(j, n_enh)，n_enh = budget-4-m。
    紧预算下 n_enh 常为 1~3，C 位并非固定 [0,2,4,6]（那是 n_enh>=4 的特例）。
    """
    n_enh = max(0, int(budget) - K_DATA - int(m))
    return [int(j + min(j, n_enh)) for j in range(K_DATA)]


def rs_positions(m: int, budget: int) -> list[int]:
    """common/parity 占用的包下标；p_recover 用此而非写死 [0,2,4,6]+[8,8+m)。"""
    ps = parity_start(m, budget)
    return common_positions(m, budget) + list(range(ps, ps + int(m)))


def expected_psnr_by_k(k: int) -> float:
    """4 档 tier PSNR 分段线性插值（冻结标定，不重新拟合）。"""
    tab = _CALIB["tier_psnr"]
    ks = sorted(tab)
    k = max(ks[0], min(ks[-1], int(k)))
    if k in tab:
        return float(tab[k])
    for lo, hi in zip(ks[:-1], ks[1:]):
        if lo <= k <= hi:
            w = (k - lo) / (hi - lo)
            return float(tab[lo] * (1 - w) + tab[hi] * w)
    return float(tab[ks[-1]])


def expected_psnr_for_m(m: int, budget: int, compressed: bool = False) -> float:
    """m 对应的期望画质 dB。compressed=True 时用压缩后实际通道数。"""
    tab = _CALIB["expected_psnr_by_m"].get(int(budget))
    if compressed:
        ctab = _CALIB["compressed_channels_by_m"].get(int(budget))
        if ctab and int(m) in ctab:
            return expected_psnr_by_k(ctab[int(m)])
    if tab and int(m) in tab:
        return float(tab[int(m)])
    n_slots = max(0, int(budget) - K_DATA - int(m))
    return expected_psnr_by_k(min(144, n_slots * 30))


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


def _ge_params(pi: float, burst: int):
    p_stay = 1.0 - 1.0 / burst
    return p_stay, pi * (1.0 - p_stay) / (1.0 - pi) if pi < 1 else 1.0


def p_recover(m: int, p_loss: float, burst_len: float, budget: int) -> float:
    """RS(4,4+m) 在 GE(p,burst) 下 common 可恢复概率（蒙特卡洛 1024）。
    seed 仅用于该数值积分，不用于模型推理。布局用 rs_positions(m,budget)。"""
    if p_loss <= 0:
        return 1.0
    p, b = float(p_loss), max(1, int(round(burst_len)))
    n = int(budget)
    p_stay, p_enter = _ge_params(p, b)
    out = np.zeros((_MC_N, n), dtype=np.uint8)
    state = (_MC_RNG.random(_MC_N) < p).astype(np.uint8)
    for i in range(n):
        out[:, i] = state
        r = _MC_RNG.random(_MC_N)
        state = np.where(state == 1, (r < p_stay).astype(np.uint8),
                         (r < p_enter).astype(np.uint8))
    pos = rs_positions(m, n)
    return float((out[:, pos].sum(axis=1) <= m).mean())


def choose_m(p_loss: float | None = None, burst_len: float | None = None,
             budget: int = 9, *, compressed: bool = False, window=None) -> int:
    """无状态期望效用最大化：argmax_m P_rec(m)*E[PSNR(m)]+(1-P_rec)*BlackPenalty。
    同分优先小 m（晴天不白买）。"""
    if window is not None:
        p_loss, burst_len = loss_state(window)
    p_loss = 0.0 if p_loss is None else float(p_loss)
    burst_len = 1.0 if burst_len is None else float(burst_len)
    cap = cap_m(budget)
    best_m, best_score = 0, -1e18
    for m in M_VALUES:
        if m > cap:
            continue
        pr = p_recover(m, p_loss, burst_len, budget)
        good = expected_psnr_for_m(m, budget, compressed=compressed)
        score = (pr * good + (1.0 - pr) * _CALIB["black_penalty_db"] - 1e-6 * m)
        if score > best_score:
            best_m, best_score = m, score
    return best_m


def byte_allocation(m: int, budget: int = 9) -> dict:
    """等实发字节配比；m 增加等价于增强槽等量减少，spread 恒 0。"""
    m = int(m)
    budget = int(budget)
    n_enh = max(0, budget - K_DATA - m)
    return dict(
        common_shards=K_DATA, parity_shards=m, enhancement_slots=n_enh,
        bytes_common=K_DATA * SHARD_BYTES, bytes_fec=m * SHARD_BYTES,
        bytes_enh=n_enh * SHARD_BYTES, bytes_pad=0,
        header_bytes=budget * APP_HEADER, ip_udp_bytes=budget * IP_UDP,
        wire_bytes=budget * PACKET_WIRE,
        parity_start=parity_start(m, budget),
        common_positions=common_positions(m, budget),
        rs_positions=rs_positions(m, budget),
        note="等实发字节；spread 恒 0；至少留 1 增强槽",
    )


class AdaptiveControllerV3:
    """有状态：每 GOP update(上一 GOP 逐包 0/1 丢包观测) -> (m, alloc)。

    compressed=True 时按压缩后可用通道数重算期望效用（Arm5）。
    window_gops 控制滑窗长度（默认 2 GOP）。
    """

    def __init__(self, budget: int = 9, window_gops: int = 2,
                 compressed: bool = False, probe_bits=None):
        self.budget = int(budget)
        self.window = deque(maxlen=max(1, window_gops) * self.budget)
        self.compressed = bool(compressed)
        self.history: list[int] = []
        if probe_bits is not None:
            self.seed_probe(probe_bits)

    def seed_probe(self, bits):
        self.window.extend([int(x) for x in bits])

    def update(self, last_gop_loss_bits=None):
        if last_gop_loss_bits is not None:
            self.window.extend([int(x) for x in last_gop_loss_bits])
        m = choose_m(window=self.window, budget=self.budget, compressed=self.compressed)
        self.history.append(m)
        return m, byte_allocation(m, self.budget)


if __name__ == "__main__":
    out = dict(
        black_penalty_db=_CALIB["black_penalty_db"],
        tier_psnr=_CALIB["tier_psnr"],
        budgets={b: dict(
            cap=cap_m(b),
            expected_psnr_by_m={m: round(expected_psnr_for_m(m, b), 4)
                                for m in range(cap_m(b) + 1)},
            decisions=[dict(p=p, burst=bu, m=choose_m(p, bu, b))
                       for p, bu in ((0.0, 2), (0.05, 2), (0.15, 4), (0.20, 6))],
        ) for b in (7, 8, 9)},
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
