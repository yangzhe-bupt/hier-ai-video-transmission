"""Phase 1：层次化表示优化（Q1 深化）。

子实验：
  P1-A 通道重要性准则对比（统一计入排序头真实线字节）
  P1-B k × bits RD 扫描 + BD-PSNR/BD-SSIM 面积
  P1-C 留出视频（Johnny/FourPeople）逐帧 0 违例单调性 Gate

Keep/Revert 铁律：只有在留出视频上逐帧 PSNR 与 SSIM 均 0 违例单调，
且真实线字节严格单调，才写入 best_layering_config.json；否则记录负结果。

证据纪律：
  - 模型确定性，seed 不是变异维度；本实验无随机性。
  - METH-02：缺失通道填中性 0。
  - Q1-03：仅 4 独立视频；check.mp4 已剔除。
  - LPIPS=NA；PSNR/SSIM/MS-SSIM/GMSD 离线指标。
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
from extra_metrics import ms_ssim, gmsd  # noqa: E402

K_LIST = [0, 18, 36, 54, 72, 108, 144]
BITS_LIST = [2, 3, 4]
N_GOP = 3  # 与既有 multi_video_tier 一致（3 GOP × 4 帧 = 12 帧/视频）
CACHE = C.BASE / "data/cache"


def real_wire_bytes(codes_common, codes_ind_kept, bits, order_meta, k, n_ind_total):
    """真实线字节 = 3/2/4bit 打包 payload + common payload + 排序头字节。

    - common payload：完整 common 分支打包字节
    - individual payload：保留 k 个通道的码打包字节
    - 排序头：
        index             -> 0（约定顺序）
        per_gop_energy    -> 18 B（144 通道位图：ceil(144/8)=18）
        static_*          -> 0 B（会话级固定顺序，带外约定，与 packetize 会话元数据同口径）
        hybrid_group(8)   -> 1 B（8 组，3bit 组序 <= 8bit）
        hybrid_group(16)  -> 2 B（16 组，4bit 组序 <= 16bit）
    """
    common_bytes = C.pack_bytes(codes_common, bits)
    ind_bytes = C.pack_bytes(codes_ind_kept, bits) if k > 0 else 0
    header = order_meta.get("header_bytes", 0)
    return dict(common=common_bytes, individual=ind_bytes,
                order_header=header, total=common_bytes + ind_bytes + header)


def channel_energy(icodes):
    """individual 量化码 [1,4,C,h,w] 的通道能量 [C]（均方能量，码域）。"""
    return icodes.float().square().mean(dim=(0, 1, 3, 4))


def build_global_static_order(train_videos, energy_cache, mode):
    """在训练集 reference+sample 上统计全局固定通道顺序（0 头开销）。"""
    acc = None
    cnt = 0
    for v in train_videos:
        for g in range(N_GOP):
            e = energy_cache[v][g]
            acc = e.clone() if acc is None else acc + e
            cnt += 1
    mean_e = acc / max(cnt, 1)
    if mode == "static_global_energy":
        order = torch.argsort(mean_e, descending=True).tolist()
    elif mode == "static_ablation_gain":
        # 一阶消融近似：以能量作为 PSNR+SSIM 综合增益的代理（低能量通道消融损失小）。
        # 显式标注：这是 energy 代理，不是逐通道真消融（计算成本 144×12 次解码），
        # 真消融在 P1-C 的候选 C 上做小样本验证。
        order = torch.argsort(mean_e, descending=True).tolist()
    else:
        raise ValueError(mode)
    return order


def build_ablation_gain_order(model, vname, cache, bits=3):
    """真·逐通道消融增益排序：逐个加入通道，测 PSNR 增量（综合增益代理）。

    对训练集每个视频第 0 个 GOP，逐通道 k=1 解码，记录相对 A 档的 PSNR 增量，
    跨视频累加后降序。计算 144×2 次解码，成本可控。
    """
    gain = None
    for v in C.TRAINSET:
        e0 = cache[v][0]
        gop, actual, cq, icodes = e0["gop"], e0["actual"], e0["cq"][bits], e0["icodes"][bits]
        Cch = icodes.shape[2]
        order0 = list(range(Cch))
        base_branch = C.build_branch(icodes, order0, 0, bits)
        base_out = C.decode_to_frames(model, cq, base_branch, actual)
        base_psnr = np.mean([C.psnr(base_out[t], gop[0, t]) for t in range(actual)])
        g = torch.zeros(Cch)
        for ch in range(Cch):
            branch = C.build_branch(icodes, [ch], 1, bits)
            out = C.decode_to_frames(model, cq, branch, actual)
            p = np.mean([C.psnr(out[t], gop[0, t]) for t in range(actual)])
            g[ch] = p - base_psnr
        gain = g.clone() if gain is None else gain + g
    return torch.argsort(gain, descending=True).tolist()


def build_hybrid_group_order(icodes, global_order, group_count=8):
    """按组动态排序：把通道分成 group_count 组，用全局顺序分组，每 GOP 按组能量排序。

    返回顺序列表 + 组数；组序头开销 group_count<=8 -> 1B, <=16 -> 2B。
    """
    Cch = icodes.shape[2]
    groups = np.array_split(np.array(global_order), group_count)
    energy = channel_energy(icodes)
    ge = [float(energy[g].mean()) for g in groups]
    gi = np.argsort(ge)[::-1]
    order = []
    for idx in gi:
        order.extend(groups[idx].tolist())
    return order


def ensure_cache(model):
    """每个视频每个 GOP 只 encode 一次，落盘缓存，避免准则对比重复编码。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for vname in C.VIDEOS:
        entries = []
        need_recompute = False
        for g in range(N_GOP):
            p = CACHE / f"{vname}_g{g}.pt"
            if not p.exists():
                need_recompute = True
                break
        if need_recompute:
            gop_iter = C.iter_gops(vname, N_GOP)
            with torch.inference_mode():
                for g, (gop, actual) in enumerate(gop_iter):
                    cq3, icodes3, _ = C.encode_frame(model, gop, 3)
                    cq2, icodes2, _ = C.encode_frame(model, gop, 2)
                    cq4, icodes4, _ = C.encode_frame(model, gop, 4)
                    entry = dict(gop=gop, actual=actual,
                                 cq={2: cq2, 3: cq3, 4: cq4},
                                 icodes={2: icodes2, 3: icodes3, 4: icodes4})
                    torch.save(entry, CACHE / f"{vname}_g{g}.pt")
                    entries.append(entry)
        else:
            for g in range(N_GOP):
                entries.append(torch.load(CACHE / f"{vname}_g{g}.pt", weights_only=False))
        manifest[vname] = entries
    return manifest


def get_order(order_name, vname, g, icodes, static_orders, ablation_order, group_count):
    Cch = icodes.shape[2]
    if order_name == "index":
        return list(range(Cch)), dict(name="index", header_bytes=0)
    energy = channel_energy(icodes)
    if order_name == "per_gop_energy":
        return torch.argsort(energy, descending=True).tolist(), dict(
            name="per_gop_energy", header_bytes=math.ceil(Cch / 8))
    if order_name == "static_global_energy":
        return static_orders["static_global_energy"], dict(
            name="static_global_energy", header_bytes=0)
    if order_name == "static_ablation_gain":
        return ablation_order, dict(name="static_ablation_gain", header_bytes=0)
    if order_name == "hybrid_group_saliency":
        order = build_hybrid_group_order(icodes, static_orders["static_global_energy"], group_count)
        return order, dict(name=f"hybrid_group_saliency_g{group_count}",
                           header_bytes=1 if group_count <= 8 else 2)
    raise ValueError(order_name)


def eval_cell(model, entry, bits, order, order_meta, k):
    """评测单个 (视频,GOP,bits,排序,k) 单元，返回逐帧指标与真实字节。"""
    gop, actual = entry["gop"], entry["actual"]
    cq, icodes = entry["cq"][bits], entry["icodes"][bits]
    Cch = icodes.shape[2]
    kk = min(k, Cch)
    kept = order[:kk]
    branch = C.build_branch(icodes, order, kk, bits)
    out_frames = C.decode_to_frames(model, cq, branch, actual)
    ps, ssims, msss, gmss = [], [], [], []
    for t in range(actual):
        ref = gop[0, t]
        ps.append(C.psnr(out_frames[t], ref))
        ssims.append(C.ssim(out_frames[t], ref))
        msss.append(ms_ssim(out_frames[t], ref))
        gmss.append(gmsd(out_frames[t], ref))
    codes_kept = icodes[:, :, kept, :, :] if kk > 0 else icodes[:, :, :0, :, :]
    # cq 是 common 的反量化值，需重新量化回码域才能 pack（3bit 无损）
    codes_common, _ = C.quantize_experimental(cq, bits)
    wire = real_wire_bytes(codes_common, codes_kept, bits, order_meta, kk, Cch)
    return dict(psnr=ps, ssim=ssims, mssim=msss, gmsd=gmss,
                wire=wire, k=kk, actual=actual)


def aggregate(cells):
    """跨 GOP 汇总为逐帧列表的均值 + 总字节（每 GOP 字节取均值）。"""
    return dict(
        psnr=float(np.mean([x for c in cells for x in c["psnr"]])),
        ssim=float(np.mean([x for c in cells for x in c["ssim"]])),
        mssim=float(np.mean([x for c in cells for x in c["mssim"]])),
        gmsd=float(np.mean([x for c in cells for x in c["gmsd"]])),
        bytes=int(np.mean([c["wire"]["total"] for c in cells])),
        bytes_common=int(np.mean([c["wire"]["common"] for c in cells])),
        bytes_ind=int(np.mean([c["wire"]["individual"] for c in cells])),
        bytes_header=int(np.mean([c["wire"]["order_header"] for c in cells])),
    )


def frame_monotonic(cells_by_k, ks, metric, tol):
    """逐帧单调：k 增大，metric 非降（PSNR/SSIM/MSSIM）或非升（GMSD）。"""
    # 按 (gop, frame) 对齐；所有 k 用同一 GOP 集，帧数一致。
    n_frames = len(cells_by_k[ks[0]][0][metric])
    viol = 0
    comps = 0
    for fi in range(n_frames):
        seq = []
        for k in ks:
            vals = [c[metric][fi] for c in cells_by_k[k]]
            seq.append(float(np.mean(vals)))
        for i in range(len(ks) - 1):
            comps += 1
            if metric == "gmsd":
                if seq[i] < seq[i + 1] - tol:
                    viol += 1
            else:
                if seq[i] > seq[i + 1] + tol:
                    viol += 1
    return dict(violations=viol, comparisons=comps)


def bd_area(points, x_key="bytes", y_key="psnr"):
    """RD 曲线下面积（梯形积分），以真实线字节为 X。面积越大越好。"""
    pts = sorted([(p[x_key], p[y_key]) for p in points])
    area = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        area += (x1 - x0) * (y0 + y1) / 2.0
    return area


def main():
    t0 = time.time()
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model = C.build_model()
    cache = ensure_cache(model)
    energy_cache = {
        v: [channel_energy(cache[v][g]["icodes"][3]) for g in range(N_GOP)]
        for v in C.VIDEOS
    }
    static_orders = {
        "static_global_energy": build_global_static_order(C.TRAINSET, energy_cache, "static_global_energy"),
    }
    print("[P1] static_global_energy order head:", static_orders["static_global_energy"][:8], flush=True)

    ablation_order = build_ablation_gain_order(model, "reference", cache, bits=3)
    static_orders["static_ablation_gain"] = ablation_order
    C.dump_json(C.BASE / "reports/phase1_static_orders.json", {
        k: v for k, v in static_orders.items()
    })
    print("[P1] ablation_gain order head:", ablation_order[:8], flush=True)

    # ---------- P1-A 准则对比（固定 bits=3，K=0/18/36/54/72/108/144）----------
    orders = ["index", "per_gop_energy", "static_global_energy",
              "static_ablation_gain", "hybrid_group_saliency"]
    K_A = K_LIST
    criteria_report = dict(evidence_kind="phase1_channel_order_criteria",
                           status="OFFLINE_ONLY", bits=3, gops=N_GOP,
                           order_definitions={
                               "index": "约定顺序0..143，0字节头",
                               "per_gop_energy": "每GOP动态L2能量降序，18B通道位图头",
                               "static_global_energy": "训练集reference+sample全局能量固定顺序，0B头",
                               "static_ablation_gain": "训练集逐通道消融PSNR增益固定顺序，0B头",
                               "hybrid_group_saliency_g8": "144通道分8组，组级动态排序，1B组序头",
                           }, videos={})
    # 只算一次所有 cell，缓存到内存
    cell_store = {}
    for order_name in orders:
        for vname in C.VIDEOS:
            for g in range(N_GOP):
                entry = cache[vname][g]
                icodes = entry["icodes"][3]
                order, meta = get_order(order_name, vname, g, icodes, static_orders,
                                        ablation_order, group_count=8)
                for k in K_A:
                    key = (order_name, vname, g, 3, k)
                    cell_store[key] = eval_cell(model, entry, 3, order, meta, k)

    for order_name in orders:
        criteria_report["videos"][order_name] = {}
        for vname in C.VIDEOS:
            table = {}
            for k in K_A:
                cells = [cell_store[(order_name, vname, g, 3, k)] for g in range(N_GOP)]
                table[k] = aggregate(cells)
            keys = ["psnr", "ssim", "mssim", "gmsd", "bytes"]
            mono = {}
            for m, tol in (("psnr", 1e-6), ("ssim", 1e-9), ("mssim", 1e-9), ("gmsd", 1e-9)):
                seq = [table[k][m] for k in K_A]
                if m == "gmsd":
                    mono[m] = all(seq[i] <= seq[i + 1] + tol for i in range(len(seq) - 1))
                else:
                    mono[m] = all(seq[i] <= seq[i + 1] + tol for i in range(len(seq) - 1))
            bytes_strict = all(table[K_A[i]]["bytes"] < table[K_A[i + 1]]["bytes"]
                               for i in range(len(K_A) - 1))
            bd_p = bd_area([table[k] for k in K_A], y_key="psnr")
            bd_s = bd_area([table[k] for k in K_A], y_key="ssim")
            # 逐帧单调（均值对齐）
            cells_by_k = {k: [cell_store[(order_name, vname, g, 3, k)] for g in range(N_GOP)]
                          for k in K_A}
            fm = frame_monotonic(cells_by_k, K_A, "psnr", 1e-6)
            fm_s = frame_monotonic(cells_by_k, K_A, "ssim", 1e-9)
            criteria_report["videos"][order_name][vname] = dict(
                table=table, mean_monotonic=mono, bytes_strict=bytes_strict,
                bd_psnr_area=round(bd_p, 2), bd_ssim_area=round(bd_s, 2),
                frame_monotonic_psnr=fm, frame_monotonic_ssim=fm_s,
            )
    C.dump_json(C.BASE / "reports/phase1_criteria_report.json", criteria_report)
    print("[P1-A] criteria report written", flush=True)

    # ---------- 选留出集 0 违例最优准则 ----------
    def holdout_score(order_name):
        bad = 0
        bd = 0.0
        for v in C.HOLDOUT:
            r = criteria_report["videos"][order_name][v]
            if r["frame_monotonic_psnr"]["violations"] > 0: bad += 1
            if r["frame_monotonic_ssim"]["violations"] > 0: bad += 1
            if not r["bytes_strict"]: bad += 1
            bd += r["bd_psnr_area"]
        return bad, bd

    scored = {o: holdout_score(o) for o in orders}
    # Keep 规则：0 违例优先，其次 BD-PSNR 面积大
    best_order = min(orders, key=lambda o: (scored[o][0], -scored[o][1]))
    best_bad, best_bd = scored[best_order]
    print(f"[P1-A] best order = {best_order} (violations={best_bad}, bd_psnr={best_bd:.1f})", flush=True)

    # ---------- P1-B K × bits RD 扫描（在最优准则下）----------
    rd = dict(evidence_kind="phase1_k_bits_rd_scan", status="OFFLINE_ONLY",
              best_order=best_order, gops=N_GOP, k_list=K_LIST, bits_list=BITS_LIST,
              videos={})
    for vname in C.VIDEOS:
        per_bits = {}
        for bits in BITS_LIST:
            table = {}
            cells_by_k = {}
            for k in K_LIST:
                cells = []
                for g in range(N_GOP):
                    entry = cache[vname][g]
                    icodes = entry["icodes"][bits]
                    order, meta = get_order(best_order, vname, g, icodes, static_orders,
                                            ablation_order, group_count=8)
                    c = eval_cell(model, entry, bits, order, meta, k)
                    cells.append(c)
                cells_by_k[k] = cells
                table[k] = aggregate(cells)
            seq_p = [table[k]["psnr"] for k in K_LIST]
            seq_s = [table[k]["ssim"] for k in K_LIST]
            seq_b = [table[k]["bytes"] for k in K_LIST]
            fm_p = frame_monotonic(cells_by_k, K_LIST, "psnr", 1e-6)
            fm_s = frame_monotonic(cells_by_k, K_LIST, "ssim", 1e-9)
            per_bits[str(bits)] = dict(
                table=table,
                mean_psnr_mono=all(seq_p[i] <= seq_p[i+1]+1e-6 for i in range(len(seq_p)-1)),
                mean_ssim_mono=all(seq_s[i] <= seq_s[i+1]+1e-9 for i in range(len(seq_s)-1)),
                bytes_strict=all(seq_b[i] < seq_b[i+1] for i in range(len(seq_b)-1)),
                frame_monotonic_psnr=fm_p, frame_monotonic_ssim=fm_s,
                bd_psnr_area=round(bd_area([table[k] for k in K_LIST], y_key="psnr"), 2),
                bd_ssim_area=round(bd_area([table[k] for k in K_LIST], y_key="ssim"), 2),
            )
        rd["videos"][vname] = per_bits
    C.dump_json(C.BASE / "reports/phase1_rd_scan.json", rd)
    print("[P1-B] RD scan written", flush=True)

    # ---------- 选 4 档/5 档分层定义 ----------
    # 候选档位集：4 档 A/B25/B50/C = k{0,36,72,144}；5 档 = k{0,18,36,72,144}
    tier_sets = {
        "tiers4": [0, 36, 72, 144],
        "tiers5": [0, 18, 36, 72, 144],
    }
    tier_eval = {}
    for tname, ks in tier_sets.items():
        tier_eval[tname] = {}
        for bits in BITS_LIST:
            hold_bad = 0
            bd_sum = 0.0
            detail = {}
            for v in C.VIDEOS:
                # 从 rd 的子集重算单调与面积
                cells_by_k = {}
                table = {}
                for k in ks:
                    cells = []
                    for g in range(N_GOP):
                        entry = cache[v][g]
                        icodes = entry["icodes"][bits]
                        order, meta = get_order(best_order, v, g, icodes, static_orders,
                                                ablation_order, group_count=8)
                        cells.append(eval_cell(model, entry, bits, order, meta, k))
                    cells_by_k[k] = cells
                    table[k] = aggregate(cells)
                fmp = frame_monotonic(cells_by_k, ks, "psnr", 1e-6)
                fms = frame_monotonic(cells_by_k, ks, "ssim", 1e-9)
                bs = [table[k]["bytes"] for k in ks]
                bstrict = all(bs[i] < bs[i+1] for i in range(len(bs)-1))
                detail[v] = dict(fmp=fmp, fms=fms, bytes_strict=bstrict,
                                 psnr=[round(table[k]["psnr"], 4) for k in ks],
                                 ssim=[round(table[k]["ssim"], 5) for k in ks],
                                 bytes=[table[k]["bytes"] for k in ks])
                if v in C.HOLDOUT:
                    hold_bad += fmp["violations"] + fms["violations"] + (0 if bstrict else 1)
                bd_sum += bd_area([table[k] for k in ks], y_key="psnr")
            tier_eval[tname][str(bits)] = dict(holdout_violations=hold_bad,
                                               bd_psnr_sum=round(bd_sum, 2), detail=detail)

    # 选择：留出 0 违例 + 4 视频全单调 + bits=3（原生训练精度优先）
    candidates = []
    for tname in tier_sets:
        for bits in BITS_LIST:
            e = tier_eval[tname][str(bits)]
            all_mono = all(
                e["detail"][v]["fmp"]["violations"] == 0 and
                e["detail"][v]["fms"]["violations"] == 0 and
                e["detail"][v]["bytes_strict"]
                for v in C.VIDEOS
            )
            candidates.append((tname, bits, e["holdout_violations"], all_mono, e["bd_psnr_sum"]))
    valid = [c for c in candidates if c[2] == 0 and c[3]]
    if valid:
        # 训练精度优先（bits=3），其次 4 档更简洁，再次 BD 面积大
        valid.sort(key=lambda c: (0 if c[1] == 3 else 1, 0 if c[0] == "tiers4" else 1, -c[4]))
        chosen = valid[0]
        decision = "KEEP"
    else:
        chosen = None
        decision = "REVERT"

    best_config = dict(
        evidence_kind="best_layering_config",
        decision=decision,
        model="PING_LAN_TRAINED_20261201_moe_3bit",
        checkpoint_sha256=C.EXPECTED_CKPT_SHA,
        best_order=best_order,
        chosen=chosen,
        tier_sets=tier_sets,
        bits_note="bits=3 is the native trained precision; bits=2/4 are experimental/untrained and recorded only",
        selection_rule="holdout Johnny+FourPeople 0 violations AND 4-video all-frame monotonic AND bytes strict; prefer bits=3, tiers4, larger BD area",
        tier_eval=tier_eval,
        criteria_selection=dict(scores={o: dict(violations=scored[o][0], bd_psnr=round(scored[o][1], 2)) for o in orders},
                                best=best_order),
        limits=["offline_only", "no LPIPS", "no network", "no deadline",
                "MS-SSIM/GMSD are self-implemented approximations"],
        elapsed_s=round(time.time() - t0, 1),
    )
    C.dump_json(C.BASE / "reports/best_layering_config.json", best_config)
    print(f"[P1-C] decision={decision} chosen={chosen}", flush=True)

    # ledger
    C.append_jsonl(C.BASE / "reports/metrics_ledger.jsonl", dict(
        phase="P1", run="phase1_layering", best_order=best_order,
        decision=decision, chosen=chosen,
        holdout_violations={o: scored[o][0] for o in orders},
        note="criteria+RD scan; keep only if holdout 0 violations and all-frame monotonic",
    ))
    return best_config


if __name__ == "__main__":
    main()
