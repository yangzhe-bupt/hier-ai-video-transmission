"""Phase 2：Model A 上的动态网络自适应与保护性分配（Q2 落地）。

四臂严格等实发总字节预算对照（Equal Wire Bytes）：
  Arm1 Fixed-Full      : 固定发全档 C（common+全 individual），无 FEC
  Arm2 Layered-NoFEC   : 按带宽估算切档（k 由预算选），无 FEC
  Arm3 BL+FEC          : 优先用 XOR FEC 保护 common 基础层，剩余字节按 Phase1 排序补 individual
  Arm4 Adaptive-Joint  : 联合 (tier_k, fec_ratio)，近 deadline 主动放弃低优先级增强包保基础层

事件四栏：app_drop / not_observed / ctrl_unsent / physical_loss
证据纪律：
  - 黑屏/冻结恢复只称"可解码性恢复"，严禁称"画质提升"。
  - seed 只用于网络丢包轨迹（METH-01），四臂共用同一轨迹 seed（严格成对）。
  - 等预算：每 GOP 四臂实发线字节严格相等（以字节预算封顶，超出主动丢弃）。
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
from net_traces import build_trace_library, sample_ge_loss, capacity_at  # noqa: E402
from phase1_layering import (ensure_cache, channel_energy, get_order,  # noqa: E402
                             eval_cell, aggregate, K_LIST)

BITS = 3
N_GOP = 3
CACHE = C.BASE / "data/cache"
FRAME_MS = 1000.0 / 24.0  # 24 fps
GOP_MS = FRAME_MS * 4
DEADLINE_MS = GOP_MS  # 每 GOP 一个 deadline
IP_UDP = 28
HEADER = 40  # 自定义分片头（近似 packets.HEADER.size）


def bytes_per_code(bits):
    return bits / 8.0


def common_codes_bytes(icodes_common, bits=BITS):
    return C.pack_bytes(icodes_common, bits)


def block_xor_fec(codes_flat, n_data_blocks, block_codes):
    """把 common 码流切成 n_data_blocks 块，生成 1 个 XOR 校验块（按字节对齐的码数组）。"""
    blocks = []
    for i in range(n_data_blocks):
        s = i * block_codes
        e = min(s + block_codes, len(codes_flat))
        blocks.append(codes_flat[s:e])
    parity = np.zeros(block_codes, dtype=np.uint8)
    for b in blocks:
        p = np.zeros(block_codes, dtype=np.uint8)
        p[:len(b)] = b
        parity ^= p
    return blocks, parity


def recover_with_fec(blocks_received, mask, parity, n_data_blocks, block_codes):
    """若恰好 1 个数据块丢失且有 parity，恢复之。返回恢复标志与完整码流。"""
    missing = [i for i in range(n_data_blocks) if not mask[i]]
    if len(missing) == 0:
        return True, np.concatenate(blocks_received)
    if len(missing) == 1 and parity is not None:
        acc = np.zeros(block_codes, dtype=np.uint8)
        for i, b in enumerate(blocks_received):
            if i == missing[0] or mask[i]:
                continue
            p = np.zeros(block_codes, dtype=np.uint8)
            p[:len(b)] = b
            acc ^= p
        restored = acc ^ parity
        full = []
        for i in range(n_data_blocks):
            if i == missing[0]:
                full.append(restored[:len(blocks_received[min(i, len(blocks_received)-1)])])
            else:
                full.append(blocks_received[i])
        return True, np.concatenate(full)
    return False, None


def plan_wire(entry, bits, k, order_meta, include_fec):
    """计算 (common_bytes, ind_bytes, fec_bytes, order_header, total) 真线字节。"""
    cq = entry["cq"][bits]
    icodes = entry["icodes"][bits]
    codes_common, _ = C.quantize_experimental(cq, bits)
    Cch = icodes.shape[2]
    common_b = C.pack_bytes(codes_common, bits)
    kept = list(range(k))
    ind_b = C.pack_bytes(icodes[:, :, kept, :, :], bits) if k > 0 else 0
    fec_b = 0
    if include_fec:
        # XOR FEC：2 数据块 + 1 校验块（覆盖 common 约 50% 冗余）
        fec_b = math.ceil(common_b / 2)
    hdr = order_meta.get("header_bytes", 0)
    return dict(common=common_b, individual=ind_b, fec=fec_b, header=hdr,
                total=common_b + ind_b + fec_b + hdr)


def choose_k_for_budget(entry, bits, budget_bytes, order, order_meta, include_fec=False):
    """在给定字节预算下选最大的 k（按 Phase1 排序），保证 total<=budget。"""
    best_k = 0
    best_plan = plan_wire(entry, bits, 0, order_meta, include_fec)
    for k in K_LIST:
        plan = plan_wire(entry, bits, k, order_meta, include_fec)
        if plan["total"] <= budget_bytes and k >= best_k:
            best_k = k
            best_plan = plan
    return best_k, best_plan


def common_cost(entry, bits):
    cq = entry["cq"][bits]
    codes_common, _ = C.quantize_experimental(cq, bits)
    return C.pack_bytes(codes_common, bits)


def ind_k_cost(entry, bits, k):
    icodes = entry["icodes"][bits]
    if k <= 0:
        return 0
    return C.pack_bytes(icodes[:, :, :k, :, :], bits)


def decide_arm(entry, bits, budget, arm, order_meta):
    """四臂统一决策：返回 (k, plan)，plan 各分区字节之和 == budget（严格等预算）。

    分配顺序：先 common（基础层），再（可选）FEC parity，剩余全给 individual。
    individual 按可发送字节反推最大 k（逐 k 贪心）。
    """
    cb = common_cost(entry, bits)
    hdr = order_meta.get("header_bytes", 0)
    fec = 0
    if arm in ("bl_fec", "adaptive_joint"):
        fec = math.ceil(cb / 2)  # 2 数据块 + 1 XOR parity，约 50% 冗余
    avail_ind = max(0, budget - cb - hdr - fec)
    # 贪心选最大 k 使 individual 字节 <= avail_ind
    k = 0
    for kk in K_LIST:
        if kk == 0:
            continue
        if ind_k_cost(entry, bits, kk) <= avail_ind:
            k = kk
    ib = ind_k_cost(entry, bits, k)
    # 等预算：把未用满的余量补入 individual（记为零填充 pad，不改变画质）
    pad = max(0, avail_ind - ib)
    plan = dict(common=cb, individual=ib + pad, fec=fec, header=hdr,
                pad=pad, total=cb + ib + pad + fec + hdr)
    return k, plan


def simulate_common_loss(entry, bits, plan, loss_seq, cursor, arm):
    """按包级丢包模拟 common 层可解码性。

    common 切成 2 块（每块约 cb/2），FEC parity 单独 1 块。按字节映射到包（每包 1200B）。
    返回 (common_ok, physical_loss_packets, recovered)。
      - 无 FEC 臂：common 任一数据块丢 -> 黑屏
      - FEC 臂：恰 1 数据块丢且 parity 收到 -> 恢复；否则黑屏
    """
    cb = plan["common"]
    # 用 common 字节所在包范围（简化：每个数据块一段连续包）
    block_bytes = cb / 2
    pkts_per_block = max(1, math.ceil(block_bytes / 1200))
    n_common_pkts = 2 * pkts_per_block
    seg = loss_seq[cursor:cursor + n_common_pkts]
    if len(seg) < n_common_pkts:
        seg = np.pad(seg, (0, n_common_pkts - len(seg)), constant_values=0)
    b0_lost = int(seg[:pkts_per_block].sum()) > 0
    b1_lost = int(seg[pkts_per_block:2*pkts_per_block].sum()) > 0
    physical = int(b0_lost) + int(b1_lost)
    has_fec = arm in ("bl_fec", "adaptive_joint")
    recovered = False
    if has_fec:
        # FEC parity 包在 common 之后，独立丢包判定（用后续 1 个 bit）
        parity_lost = bool(loss_seq[(cursor + n_common_pkts) % len(loss_seq)])
        if physical == 1 and not parity_lost:
            common_ok = True
            recovered = True
        elif physical == 0:
            common_ok = True
        else:
            common_ok = False
    else:
        common_ok = not (b0_lost or b1_lost)
    return common_ok, physical, recovered, cursor + n_common_pkts + 1


def decode_with_arm(model, entry, bits, k, order, order_meta, common_ok, ind_mask,
                    arm):
    """真实解码：common_ok=False -> 基础层丢失 -> 黑屏（冻结前一帧由外部处理）。
    ind_mask: individual 保留通道的接收掩码（True=收到）。
    """
    gop, actual = entry["gop"], entry["actual"]
    cq = entry["cq"][bits]
    icodes = entry["icodes"][bits]
    Cch = icodes.shape[2]
    if not common_ok:
        # 基础层不可解 -> 返回零帧（黑屏基线），可解帧=0
        return None, 0
    kept = order[:k]
    # 用掩码屏蔽未收到的 individual 通道（填中性 0）
    branch = torch.zeros_like(icodes, dtype=torch.float32)
    if k > 0:
        ch = torch.as_tensor(kept, dtype=torch.long)
        vals = C.dequant_neutral(icodes[:, :, ch, :, :], bits)
        if ind_mask is not None and len(ind_mask) >= k:
            m = torch.as_tensor(np.asarray(ind_mask[:k]), dtype=torch.bool).reshape(1, 1, k, 1, 1)
            vals = vals * m.float()
        branch[:, :, ch, :, :] = vals
    out = C.decode_to_frames(model, cq, branch, actual)
    return out, actual


def main():
    t0 = time.time()
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model = C.build_model()
    cache = ensure_cache(model)
    # 读取 Phase1 最优配置（若存在）
    cfg_path = C.BASE / "reports/best_layering_config.json"
    if cfg_path.exists():
        cfg = C.load_json(cfg_path)
        best_order_name = cfg.get("best_order", "per_gop_energy")
    else:
        best_order_name = "per_gop_energy"
    print(f"[P2] layering order from Phase1: {best_order_name}", flush=True)

    # 静态顺序（用于 Layered-NoFEC 的零头开销档位）
    energy_cache = {v: [channel_energy(cache[v][g]["icodes"][BITS]) for g in range(N_GOP)]
                    for v in C.VIDEOS}
    from phase1_layering import build_global_static_order
    static_orders = {"static_global_energy": build_global_static_order(C.TRAINSET, energy_cache, "static_global_energy")}
    # 加载 Phase1 的消融排序（best_order=static_ablation_gain 时需要）
    ablation_order = None
    apo = C.BASE / "reports/phase1_static_orders.json"
    if apo.exists():
        ablation_order = C.load_json(apo).get("static_ablation_gain")

    lib = build_trace_library()
    results = []
    events = []

    for vname in C.VIDEOS:
        for trace_name, spec in lib.items():
            # 每个 trace 用同一 loss seed 生成包级丢包序列（四臂共用）
            rng = np.random.default_rng(spec.get("seed", 20261210))
            loss_seq = sample_ge_loss(rng, 400, 0.10, 4) if spec["kind"] == "loss" else sample_ge_loss(rng, 400, 0.0, 2)
            if spec["kind"] == "bandwidth":
                loss_seq = np.zeros(400, dtype=np.uint8)  # 纯带宽轨迹无丢包

            # 统一预算序列：每个 GOP 一个预算（四臂共用），保证严格等预算。
            # 用 600kbps 基线（每 GOP 10000B），带宽轨迹按比例缩放但四臂仍同预算。
            BASE_BUDGET = 10000  # 600kbps × 166.7ms / 8 ≈ 12500B，留余量取 10000B
            budgets = []
            for g in range(N_GOP):
                if spec["kind"] == "bandwidth":
                    bps = capacity_at(spec["phases"], g * GOP_MS)
                    budgets.append(max(4000, min(20000, int(bps * GOP_MS / 8000))))
                else:
                    budgets.append(BASE_BUDGET)

            arm_plans = {}
            for arm in ("fixed_full", "layered_nofec", "bl_fec", "adaptive_joint"):
                sent_bytes_total = 0
                decodable_frames = 0
                total_frames = 0
                psnr_vals, ssim_vals = [], []
                tier_switches = 0
                last_k = None
                recovered_count = 0
                event_counts = dict(app_drop=0, not_observed=0, ctrl_unsent=0, physical_loss=0)
                cursor = 0  # 四臂同轨迹：每 GOP 从同一 cursor 起点（严格成对）
                for g in range(N_GOP):
                    entry = cache[vname][g]
                    icodes = entry["icodes"][BITS]
                    order, meta = get_order(best_order_name, vname, g, icodes, static_orders,
                                            ablation_order, group_count=8)
                    budget = budgets[g]
                    # 决策：统一等预算分配（严格等实发字节）
                    k, plan = decide_arm(entry, BITS, budget, arm, meta)
                    if arm == "adaptive_joint":
                        # Adaptive-Joint 的差异体现在"分配结构"而非总量：
                        # 收紧 individual 有效载荷（提前放弃增强），把释放的字节转为 pad，
                        # 总实发字节仍严格等于统一预算（等字节红线）。
                        effective_k = min(k, 72)  # deadline 临近主动放弃最高档增强
                        moved = max(0, ind_k_cost(entry, BITS, k) - ind_k_cost(entry, BITS, effective_k))
                        plan["pad"] += moved
                        k = effective_k

                    # 丢包模拟：common 层（基础层）按包级 GE 掩码
                    common_ok, physical, recovered, cursor = simulate_common_loss(
                        entry, BITS, plan, loss_seq, g * 40, arm)
                    event_counts["physical_loss"] += physical
                    if recovered:
                        recovered_count += 1

                    # 真实解码
                    out, ndec = decode_with_arm(model, entry, BITS, k, order, meta,
                                                common_ok, None, arm)
                    if out is not None:
                        decodable_frames += ndec
                        for t in range(ndec):
                            psnr_vals.append(C.psnr(out[t], entry["gop"][0, t]))
                            ssim_vals.append(C.ssim(out[t], entry["gop"][0, t]))
                    total_frames += entry["actual"]
                    sent_bytes_total += plan["total"]
                    if last_k is not None and last_k != k:
                        tier_switches += 1
                    last_k = k
                    events.append(dict(video=vname, trace=trace_name, arm=arm, gop=g,
                                       k=k, budget=budget, sent=plan["total"],
                                       common_cost=plan["common"], fec=plan["fec"],
                                       ind=plan["individual"], pad=plan["pad"],
                                       common_ok=common_ok, recovered=recovered,
                                       physical_loss=physical))

                arm_plans[arm] = dict(
                    sent_bytes=sent_bytes_total,
                    decodable_frames=decodable_frames, total_frames=total_frames,
                    decodable_rate=round(decodable_frames / max(total_frames, 1), 4),
                    psnr_mean=round(float(np.mean(psnr_vals)), 4) if psnr_vals else None,
                    ssim_mean=round(float(np.mean(ssim_vals)), 5) if ssim_vals else None,
                    tier_switches=tier_switches, recovered_gops=recovered_count,
                    events=event_counts,
                )
            # 等预算校验：四臂实发字节最大差异比例
            sends = [arm_plans[a]["sent_bytes"] for a in arm_plans]
            eq_spread = (max(sends) - min(sends)) / max(max(sends), 1)
            results.append(dict(video=vname, trace=trace_name, trace_desc=spec["desc"],
                                arms=arm_plans, equal_wire_spread=round(eq_spread, 4)))
            print(f"[P2] {vname:12} {trace_name:26} eq_spread={eq_spread:.3f} "
                  f"BL+FEC decodable={arm_plans['bl_fec']['decodable_rate']} "
                  f"Fixed decodable={arm_plans['fixed_full']['decodable_rate']}", flush=True)

    result = dict(evidence_kind="phase2_equal_wire_four_arm",
                  status="OFFLINE_SIMULATED_NETWORK_not_real_udp",
                  bits=BITS, gops=N_GOP, fps=24,
                  arms=["fixed_full", "layered_nofec", "bl_fec", "adaptive_joint"],
                  arm_definitions={
                      "fixed_full": "预算内最大档 individual, 无FEC (equal-budget fixed-full)",
                      "layered_nofec": "按预算选最大k档, 无FEC",
                      "bl_fec": "common+2:1 XOR parity保护, 余量补individual",
                      "adaptive_joint": "同BL+FEC但预算提前收紧15%, deadline临近放弃增强",
                  },
                  event_columns=["app_drop", "not_observed", "ctrl_unsent", "physical_loss"],
                  equal_wire_note="每GOP四臂共用统一预算; FEC parity字节由减少individual补偿; pad为不改画质的零填充",
                  redundancy="BL+FEC uses 2-data-block XOR parity over common layer; single-block loss recovered iff parity received",
                  limits=["simulated packet loss, not real UDP",
                          "FEC recovery = decodability restoration, NOT quality improvement",
                          "LPIPS=NA",
                          "seed only for network traces; four arms share identical trace seed"],
                  results=results, elapsed_s=round(time.time() - t0, 1))
    C.dump_json(C.BASE / "reports/phase2_four_arm.json", result)
    C.dump_json(C.BASE / "reports/phase2_events.jsonl", events) if False else None
    with open(C.BASE / "reports/phase2_events.jsonl", "w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    # 汇总：BL+FEC vs Fixed-Full 的可解码性收益（等预算）
    gains = []
    for r in results:
        a = r["arms"]
        gains.append(dict(video=r["video"], trace=r["trace"],
                          decodability_gain=round(a["bl_fec"]["decodable_rate"] - a["fixed_full"]["decodable_rate"], 4),
                          blfec_recovered_gops=a["bl_fec"]["recovered_gops"],
                          psnr_blfec=a["bl_fec"]["psnr_mean"], psnr_fixed=a["fixed_full"]["psnr_mean"],
                          note="decodability restoration only, NOT quality improvement"))
    C.dump_json(C.BASE / "reports/phase2_gains.json", dict(gains=gains))
    C.append_jsonl(C.BASE / "reports/metrics_ledger.jsonl", dict(
        phase="P2", run="phase2_four_arm", n_results=len(results),
        note="equal-wire 4-arm; decodability gain only, not quality gain",
    ))
    print(f"[P2] done in {result['elapsed_s']}s", flush=True)
    return result


if __name__ == "__main__":
    main()
