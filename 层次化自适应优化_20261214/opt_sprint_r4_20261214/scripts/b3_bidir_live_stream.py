# -*- coding: utf-8 -*-
"""第四轮任务1：真实双向 UDP 回传闭环 + 接收端冻帧错误隐藏。

单进程内双端用真实 loopback UDP socket 通信：
  正向：发送端逐包 sendto（pacing + 丢包位注入）→ 接收端 recvfrom；
  反向：接收端每 GOP 处理完把反馈包（<=15B payload，含头<=43B）sendto 回发送端反馈端口
        （settimeout 20ms），反向链路用同一 pi 决定反馈包是否到达。

因果性（核心）：
  Mode_A_Unidir_NonCausal：复用第三轮非因果写法 choose_m(pi, burst) —— 标注非因果，仅对照。
  Mode_B/C_Bidir_Causal_Black/Freeze：m 只能来自反馈端口真实收到的 last_gop_loss_bits，
        controller.update(bits) 决定；超时未收到则保守维持/提升 m。绝不读 trace 的 pi/burst 选 m。

冻帧口径红线：FREEZE_CONCEAL 的 decodable=False，不计入 true_decodable_rate；
  psnr_decoded_only / psnr_all_with_black / psnr_all_with_freeze 三口径分列。

用法（独占 CPU 串行，一次一个进程）：
  python b3_bidir_live_stream.py --mode A --budget 8 [--smoke]
  python b3_bidir_live_stream.py --mode B --budget 8 [--smoke]
  python b3_bidir_live_stream.py --mode C --budget 8 [--smoke]
"""
from __future__ import annotations
import argparse
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import torch

import r4_common as K

MODE_NAMES = {
    "A": "Mode_A_Unidir_NonCausal",
    "B": "Mode_B_Bidir_Causal_Black",
    "C": "Mode_C_Bidir_Causal_Freeze",
}
USE_FREEZE = {"A": False, "B": False, "C": True}
CAUSAL = {"A": False, "B": True, "C": True}


def udp_send_recv_span(packets, loss_bits, pacing_bps=600000):
    """单片一包回环；返回 (received[(idx,pkt)], sent_wire, recv_wire, pacing_ms, recv_span_ms)。"""
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0)); port = rx.getsockname()[1]; rx.settimeout(0.4)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    per_byte_s = 8.0 / pacing_bps
    t0 = time.perf_counter()
    received, pacing_ms = [], 0.0
    t_first = t_last = None
    for i, pkt in enumerate(packets):
        due = t0 + i * K.PACKET_WIRE * per_byte_s
        now = time.perf_counter()
        if due > now:
            time.sleep(due - now)
            pacing_ms += (due - now) * 1000.0
        if not loss_bits[i]:
            tx.sendto(pkt + b"\x00" * K.IP_UDP, ("127.0.0.1", port))
            try:
                data, _ = rx.recvfrom(65535)
                received.append((i, data[:len(pkt)]))
                tc = time.perf_counter()
                if t_first is None:
                    t_first = tc
                t_last = tc
            except socket.timeout:
                pass
    recv_span_ms = (t_last - t_first) * 1000.0 if (t_first is not None and t_last is not None) else 0.0
    tx.close(); rx.close()
    return received, len(packets) * K.PACKET_WIRE, len(received) * K.PACKET_WIRE, pacing_ms, recv_span_ms


def make_sessions():
    import onnxruntime as ort
    from fast_decoder import FastDecoder
    torch.set_num_threads(16)
    so = ort.SessionOptions(); so.intra_op_num_threads = 16
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_enc = ort.InferenceSession(str(K.ENCODER_ONNX), so, providers=["CPUExecutionProvider"])
    fd = FastDecoder("ort", threads=16)
    return sess_enc, fd


def encode_gop(sess_enc, gop):
    out = sess_enc.run(None, {sess_enc.get_inputs()[0].name: gop.numpy()})
    cc, _ = C_quant(torch.from_numpy(out[0]))
    ci, _ = C_quant(torch.from_numpy(out[1]))
    return cc, ci


def C_quant(t):
    return K.C.quantize_experimental(t, K.BITS)


def natural_bytes(cc, ci):
    _, cs, ix = K.E.compress_codes(cc.numpy(), ci.numpy(), b"\x00" * 18, K.E.DEFAULT_SCHEME)
    return len(cs) + len(ix) + 18


def run(mode: str, budget: int, smoke: bool = False):
    import tight_adaptive_v3 as T
    t0 = time.perf_counter()
    trace_d, loss_mat, fb_drop = K.load_trace(budget)
    seq = K.A.load_video()          # 75 GOP（FourPeople60 + Johnny15）
    sess_enc, fd = make_sessions()

    cap = T.cap_m(budget)
    ctrl = T.AdaptiveControllerV3(budget=budget, compressed=True, window_gops=2)
    # 保底状态
    last_m, miss_streak = 0, 0

    # 反向 UDP：发送端绑定反馈端口（20ms 超时），接收端持有发送 socket
    fb_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    fb_rx.bind(("127.0.0.1", 0)); fb_port = fb_rx.getsockname()[1]; fb_rx.settimeout(0.02)
    fb_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    if smoke:
        seq_use = seq[:3]
    else:
        seq_use = seq

    # 预热 3 GOP（ORT session 冷启动，不计时不统计）
    for k in range(3):
        g = seq[min(k, len(seq) - 1)][2]
        cc, ci = encode_gop(sess_enc, g)
        order = K.energy_order(ci)
        pkts, cmn, _ = K.rs_build(cc, ci, 0, order, budget)
        rcv = [(i, p) for i, p in enumerate(pkts)]
        cq, ch, _ = K.rs_recover(rcv, ci, order, 0, cmn, budget)
        if cq is not None:
            fd.decode(cq, K.branch_from(ci, ch))
    print(f"[{MODE_NAMES[mode]} b{budget}] warmed 3 GOP", flush=True)

    detail = []
    recv_bm_history = []           # 接收端观测到的逐 GOP 丢包位图（用于 recent_3）
    freeze_frame = None            # 最近一次成功解码的最后一帧 uint8 (256,256,3)
    gt_frames, rec_frames = [], []
    sent_wire_total = recv_wire_total = natural_total = 0
    fb_sent = fb_arrived = 0
    fb_wire_total = 0
    enc_ms_list, dec_ms_list, proc_ms_list, e2e_ms_list, fb_proc_ms_list = [], [], [], [], []
    psnr_decoded, ssim_decoded = [], []
    psnr_black_all, psnr_freeze_all = [], []
    dec_ok = freeze_gop = 0

    for i, (name, gi, gop) in enumerate(seq_use):
        t_gop = time.perf_counter()
        pi, burst = K.seg_pi(i), 4

        # ---- 发送端： strictly causal 的 m 决策 ----
        t_enc = time.perf_counter()
        cc, ci = encode_gop(sess_enc, gop)
        order = K.energy_order(ci)
        fb_info = None
        fb_wait_ms = 0.0
        if not CAUSAL[mode]:
            # Mode A 非因果对照：直接用轨迹参数（明确标注，仅作对照）
            m = T.choose_m(0.0 if pi == 0 else pi, burst, budget, compressed=True)
            m = max(0, min(m, cap))
        else:
            # Mode B/C：只从真实 UDP 反馈端口取丢包位图；超时保底
            fb_info, got, fb_wait_ms = K.drain_feedback(fb_rx, budget)
            if fb_info is not None:
                m, _alloc = ctrl.update(fb_info["loss_bits"])
                m = max(0, min(int(m), cap))
                last_m, miss_streak = m, 0
            else:
                miss_streak += 1
                m = last_m                                  # 保守维持
                if miss_streak >= 2:                        # 连续丢反馈→保守提升
                    m = min(cap, last_m + 1)
                    last_m = m
        enc_ms = (time.perf_counter() - t_enc) * 1000.0 / 4.0
        enc_ms_list.append(enc_ms)

        pkts, cmn, enh_ch = K.rs_build(cc, ci, m, order, budget)
        nat = natural_bytes(cc, ci)
        natural_total += nat

        # ---- 正向 UDP（逐包共用同一丢包向量）----
        loss = loss_mat[i].astype(int)
        t_net = time.perf_counter()
        received, sent_wire, recv_wire, pacing_ms, recv_span_ms = udp_send_recv_span(pkts, loss)
        sent_wire_total += sent_wire
        recv_wire_total += recv_wire

        # 接收端观测到的本 GOP 丢包位图（1=丢）
        # 反馈包字段契约：bitmaps3[0]=本 GOP，[1]=前 1 GOP，[2]=前 2 GOP（防单包丢失断档）
        recv_idx = {idx for idx, _ in received}
        bm_i = [0 if j in recv_idx else 1 for j in range(budget)]
        recent3 = [bm_i] + recv_bm_history[:2]        # 本 GOP 在前；recv_bm_history 存历史（最新在前）
        while len(recent3) < 3:
            recent3.append([0] * budget)
        recent3 = recent3[:3]
        recv_bm_history = recent3                      # 供下一 GOP 构造（[0] 变成本 GOP 的历史）

        # ---- 接收端恢复/解码/错误隐藏 ----
        t_dec = time.perf_counter()
        cq, channels, reason = K.rs_recover(received, ci, order, m, cmn, budget)
        decodable = cq is not None
        status = "DECODED"
        if decodable:
            out = fd.decode(cq, K.branch_from(ci, channels))
            rec_u8 = np.stack([K.tensor_to_u8(out[0, t]) for t in range(4)])
            freeze_frame = rec_u8[3].copy()                  # 缓存最后一帧
            dec_ok += 1
        else:
            if USE_FREEZE[mode] and freeze_frame is not None:
                rec_u8 = np.stack([freeze_frame.copy() for _ in range(4)])
                status = "FREEZE_CONCEAL"
                freeze_gop += 1
            else:
                rec_u8 = K.black_u8(gop)
                status = "BLACK" if not USE_FREEZE[mode] else "BLACK_NO_REF"
        dec_ms = (time.perf_counter() - t_dec) * 1000.0 / 4.0
        dec_ms_list.append(dec_ms)

        # 逐帧指标（256x256）
        ps, ss = K.frame_psnr_ssim(rec_u8, gop)
        gb = K.black_u8(gop)
        psb, _ = K.frame_psnr_ssim(gb, gop)
        gf = np.stack([(freeze_frame if freeze_frame is not None else gb[0]) for _ in range(4)])
        psf, _ = K.frame_psnr_ssim(gf, gop)
        psnr_black_all.extend(psb)
        psnr_freeze_all.extend(psf if USE_FREEZE[mode] else psb)
        if decodable:
            psnr_decoded.extend(ps); ssim_decoded.extend(ss)

        # ---- 反向 UDP 反馈（仅因果模式）----
        fb_proc_ms = 0.0
        if CAUSAL[mode]:
            t_fb = time.perf_counter()
            fb_payload = K.make_feedback(i, recent3, decodable,
                                         recv_wire, round(recv_span_ms))
            if not fb_drop[i]:
                fb_tx.sendto(fb_payload, ("127.0.0.1", fb_port))
                fb_sent += 1
                fb_wire_total += K.FB_WIRE
            fb_arrived += 0  # 到达数在下一 GOP drain 时按 gop_idx 统计
            fb_proc_ms = (time.perf_counter() - t_fb) * 1000.0 + fb_wait_ms
        fb_proc_ms_list.append(fb_proc_ms)

        e2e_ms = (time.perf_counter() - t_gop) * 1000.0
        proc_ms = e2e_ms - pacing_ms   # 扣掉 UDP pacing 人为节流
        proc_ms_list.append(proc_ms); e2e_ms_list.append(e2e_ms)

        gt_frames.append(K.gt_u8(gop)); rec_frames.append(rec_u8)
        detail.append(dict(
            idx=i, video=name, gop_in_video=gi, seg=K.seg_name(i), pi=pi, burst=burst,
            m=int(m), causal=CAUSAL[mode], mode=MODE_NAMES[mode],
            physical_loss=int(loss.sum()), loss_positions=[j for j in range(budget) if loss[j]],
            sent_wire=sent_wire, recv_wire=recv_wire, natural_bytes=nat,
            recover=reason, decodable=bool(decodable), status=status, freeze=bool(status == "FREEZE_CONCEAL"),
            channels_kept=int(len(set(channels))) if decodable and channels else 0,
            psnr=round(float(np.mean(ps)), 4), ssim=round(float(np.mean(ss)), 5),
            psnr_frames=[round(float(x), 4) for x in ps], ssim_frames=[round(float(x), 5) for x in ss],
            enc_ms=round(enc_ms, 3), dec_ms=round(dec_ms, 3),
            proc_ms=round(proc_ms, 2), e2e_ms=round(e2e_ms, 2), pacing_ms=round(pacing_ms, 2),
            feedback_sent=bool(CAUSAL[mode] and not fb_drop[i]),
            feedback_dropped_by_link=bool(fb_drop[i]) if CAUSAL[mode] else None,
            feedback_info=(dict(gop_idx=fb_info["gop_idx"], loss_bits=fb_info["loss_bits"],
                                decodable=fb_info["decodable"], recv_bytes=fb_info["recv_bytes"],
                                recv_span_ms=fb_info["recv_span_ms"]) if fb_info else None),
            feedback_miss_streak=miss_streak, feedback_proc_ms=round(fb_proc_ms, 3),
        ))
        if (i + 1) % 25 == 0 or i == len(seq_use) - 1:
            print(f"[{MODE_NAMES[mode]} b{budget}] {i+1}/{len(seq_use)} seg={K.seg_name(i)} "
                  f"m={m} status={status} psnr={detail[-1]['psnr']}", flush=True)

    fb_rx.close(); fb_tx.close()

    n = len(seq_use)
    secs = n * 4 / 24.0
    # 反馈到达数：按发送端实际收到反馈的 GOP 计（feedback_info 非 None 的 detail 数）
    fb_arrived = sum(1 for d in detail if d["feedback_info"] is not None)
    # 反馈回传码率（真实 wire，含 IP/UDP 头）
    fb_kbps = round(fb_wire_total * 8 / secs / 1000.0, 3) if CAUSAL[mode] else None
    nat_kbps = round(natural_total * 8 / secs / 1000.0, 2)

    def avg(xs):
        return round(float(np.mean(xs)), 5) if xs else None

    report = dict(
        agent="main-r4-task1", mode=MODE_NAMES[mode], mode_code=mode, causal=CAUSAL[mode],
        use_black_conceal=not USE_FREEZE[mode], use_freeze=USE_FREEZE[mode],
        created_at="2026-12-14", evidence_kind="bidir_udp_loopback_causal_concealment",
        status="MEASURED_local_loopback_not_internet",
        budget_packets=budget, packet_wire=K.PACKET_WIRE,
        wire_per_gop=K.WIRE_PER_GOP_BUDGET[budget], spread=0.0,
        video_sources={nm: sum(1 for d in detail if d["video"] == nm)
                       for nm in ("FourPeople", "Johnny")},
        n_gop=n, n_frame=n * 4, no_precache=True, streaming=True,
        seed=trace_d["seed"], trace_segments=trace_d["segments"],
        video_natural_kbps=nat_kbps,
        wire_kbps=round(sent_wire_total * 8 / secs / 1000.0, 2),
        audio_billing={str(a): dict(kbps=a, combined=round(nat_kbps + a, 2)) for a in K.AUDIO_KBPS},
        summary=dict(
            true_decodable_rate=round(dec_ok / n, 4),
            black_gop_count=sum(1 for d in detail if d["status"] == "BLACK"),
            freeze_gop_count=freeze_gop,
            psnr_decoded_only=avg(psnr_decoded),
            psnr_all_with_black=avg(psnr_black_all),
            psnr_all_with_freeze=avg(psnr_freeze_all),
            ssim_decoded_only=avg(ssim_decoded),
            feedback_sent=fb_sent, feedback_arrived=fb_arrived,
            feedback_arrival_rate=round(fb_arrived / max(1, fb_sent), 4) if CAUSAL[mode] else None,
            feedback_kbps=fb_kbps,
            enc_ms_per_frame=avg(enc_ms_list), dec_ms_per_frame=avg(dec_ms_list),
            proc_ms_per_gop=avg(proc_ms_list),
            proc_ms_per_frame=round(float(np.mean(proc_ms_list)) / 4, 3) if proc_ms_list else None,
            e2e_ms_per_frame_with_pacing=round(float(np.mean(e2e_ms_list)) / 4, 3) if e2e_ms_list else None,
            feedback_proc_ms_per_gop=avg(fb_proc_ms_list),
        ),
        concealment_note=("FREEZE_CONCEAL decodable=False，不计入 true_decodable_rate；"
                          "psnr_all_with_freeze 为观感兜底口径，非画质提升"),
        causality_note=("Mode_A 用 choose_m(pi,burst) 非因果，仅对照；"
                        "Mode_B/C 的 m 仅来自真实反馈位图，pi/burst 不进控制器"
                        if CAUSAL[mode] else "非因果：直接使用轨迹 pi/burst"),
        limits=["本机回环非真实互联网", "丢包为程序注入 GE 突发且三 Mode 逐包共用同一轨迹",
                "缺失通道填中性0.0", "LPIPS=NA", "Model A 3bit 未混用 Model B",
                "可解码性恢复/冻帧兜底不等于画质提升", "真实不重复GOP禁循环拼接",
                "反向反馈包<=15B payload（含IP/UDP头<=43B）"],
        elapsed_s=round(time.perf_counter() - t0, 1),
        detail=detail,
    )

    # 产物路径
    if smoke:
        rp = K.EXP / f"smoke_{mode}_b{budget}.json"
        K.dump_json(rp, report)
    else:
        K.dump_json(K.EXP / f"run_{mode}_b{budget}.json", report)
        # detail 追加到按预算汇总的 jsonl（含 mode 字段）
        with open(K.EXP / f"task1_detail_budget{budget}.jsonl", "a", encoding="utf-8") as f:
            for d in detail:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        # 保存重建帧（供任务2视频）：仅 budget=8 的 B/C 与 GT
        if budget == 8 and mode in ("B", "C"):
            fdir = K.EXP / "task2_visual_ab" / "frames"
            fdir.mkdir(parents=True, exist_ok=True)
            np.save(fdir / f"recon_mode_{mode}_b8.npy", np.concatenate(rec_frames, axis=0))
            if mode == "B":
                np.save(fdir / "gt_b8.npy", np.concatenate(gt_frames, axis=0))
    print(f"[{MODE_NAMES[mode]} b{budget}] DONE {report['elapsed_s']}s "
          f"true_dec={report['summary']['true_decodable_rate']} "
          f"freeze={freeze_gop} psnr_dec={report['summary']['psnr_decoded_only']} "
          f"fb_arrive={fb_arrived}/{fb_sent}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["A", "B", "C"], required=True)
    ap.add_argument("--budget", type=int, choices=[8, 9], required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run(args.mode, args.budget, args.smoke)
