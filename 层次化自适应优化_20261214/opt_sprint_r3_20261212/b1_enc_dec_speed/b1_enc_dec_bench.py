# -*- coding: utf-8 -*-
"""阶段B1：独占低负载编码器测速 + 端到端双端耗时拆账（第三轮）。

前提：阶段A全部结束，后台无其他 Python 高负载进程。运行前记录 CPU 占用。
先 1 GOP 烟雾，再全量。所有产物只写 b1_enc_dec_speed/。

测量（预热 3 GOP，连续 50 GOP = 200 帧）：
  1) PyTorch encode(8线程) vs ORT FP32 encode(intra_op ∈ {6,8,12,16} × SEQUENTIAL)
     记录 mean_ms / p95_ms / max_ms / on_time(<41.67ms) 比例（单帧=GOP耗时/4）
  2) 发送端纯处理(encode+compress+rs_encode)/帧；接收端纯处理(rs_recover+decompress+decode)/帧
  3) 明确回答：发送端、接收端各自能不能在独占 CPU 压进 41.67ms/帧？

口径：模型最小推理粒度 1 GOP=4 帧；LPIPS=NA；不动权重。
编码输入 gop [1,4,3,256,256]；encoder.onnx 输出 common [1,1,120,8,8] / individual [1,4,144,4,4]。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R3 = HERE.parent
ROOT = R3.parent
OVN = ROOT / "overnight_iter_20261210"
S1 = ROOT / "opt_sprint_20261211"
S2 = ROOT / "opt_sprint_r2_20261211"
SUB2 = R3 / "sub2_enc_and_longgop"
for p in [str(OVN / "scripts"), str(S1 / "sub2_speed"), str(S1 / "sub3_fec_adapt"),
          str(S1 / "sub1_quant"), str(S2 / "sub2_entropy_v2"), str(S2 / "sub1_adapt_v2"),
          str(SUB2)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import common as C  # noqa: E402
from adaptive import codec  # noqa: E402

BITS = 3
REALTIME_MS = 41.67
ENCODER_ONNX = SUB2 / "encoder.onnx"
DECODER_ONNX = S1 / "sub2_speed" / "decoder.onnx"
N_WARM_GOP = 3
N_RUN_GOP = 50
RESULTS = HERE / "report.json"


def get_cpu_load():
    """Windows 无 /proc/loadavg，用 wmic 采一次 CPU 占用百分比。"""
    try:
        out = subprocess.run(["wmic", "cpu", "get", "loadpercentage"],
                             capture_output=True, text=True, timeout=8).stdout
        vals = [int(x) for x in out.split() if x.strip().isdigit()]
        return dict(wmic_load_percent=round(float(np.mean(vals)), 1) if vals else None,
                    raw=" ".join(out.split())[:120])
    except Exception as ex:
        return dict(unavailable=f"{type(ex).__name__}: {str(ex)[:80]}")


def load_real_gops():
    """从 4 个独立视频现读真实不重复 GOP，凑够 N_WARM_GOP+N_RUN_GOP 个。"""
    pool = []
    for v in C.VIDEOS:
        if v == "reference":  # 只取一个视频即可构造足够池，避免读全部慢
            pass
    # 优先 FourPeople（约30 GOP）+ Johnny，现编现读
    for name in ("FourPeople", "Johnny", "reference", "sample"):
        try:
            for gop, actual in C.iter_gops(name, count=60):
                if actual < 4:
                    continue
                pool.append(gop)
                if len(pool) >= N_WARM_GOP + N_RUN_GOP + 4:
                    break
        except Exception as ex:
            print(f"[B1] skip {name}: {type(ex).__name__} {str(ex)[:80]}", flush=True)
        if len(pool) >= N_WARM_GOP + N_RUN_GOP + 4:
            break
    if len(pool) < N_WARM_GOP + 2:
        raise RuntimeError(f"too few real GOPs: {len(pool)}")
    return pool


def bench_torch_encode(model, pool, threads=8):
    torch.set_num_threads(threads)
    gop = pool[0]
    for _ in range(N_WARM_GOP):
        with torch.inference_mode():
            codec.encode(model, gop)
    per_frame = []
    for i in range(N_RUN_GOP):
        t = time.perf_counter()
        with torch.inference_mode():
            codec.encode(model, pool[i % len(pool)])
        per_frame.append((time.perf_counter() - t) * 1000.0 / 4.0)
    a = np.array(per_frame)
    return dict(engine="pytorch", threads=threads,
                mean_ms=round(float(a.mean()), 3),
                p50_ms=round(float(np.percentile(a, 50)), 3),
                p95_ms=round(float(np.percentile(a, 95)), 3),
                max_ms=round(float(a.max()), 3),
                on_time_ratio=round(float((a <= REALTIME_MS).mean()), 4),
                n_frames=len(per_frame))


def bench_ort_encode(pool, intra, inter=2, mode="SEQUENTIAL"):
    import onnxruntime as ort
    if not ENCODER_ONNX.exists():
        return dict(status="encoder.onnx missing", path=str(ENCODER_ONNX))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = intra
    so.inter_op_num_threads = inter
    so.execution_mode = (ort.ExecutionMode.ORT_SEQUENTIAL if mode == "SEQUENTIAL"
                         else ort.ExecutionMode.ORT_PARALLEL)
    sess = ort.InferenceSession(str(ENCODER_ONNX), so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    arrs = [g.numpy() for g in pool]
    for i in range(N_WARM_GOP):
        sess.run(None, {in_name: arrs[i % len(arrs)]})
    per_frame = []
    for i in range(N_RUN_GOP):
        t = time.perf_counter()
        sess.run(None, {in_name: arrs[i % len(arrs)]})
        per_frame.append((time.perf_counter() - t) * 1000.0 / 4.0)
    a = np.array(per_frame)
    return dict(engine="ort_fp32", intra=intra, inter=inter, mode=mode,
                mean_ms=round(float(a.mean()), 3),
                p50_ms=round(float(np.percentile(a, 50)), 3),
                p95_ms=round(float(np.percentile(a, 95)), 3),
                max_ms=round(float(a.max()), 3),
                on_time_ratio=round(float((a <= REALTIME_MS).mean()), 4),
                n_frames=len(per_frame))


def smoke(model, pool):
    """10 秒烟雾：编码 PyTorch/ORT 各跑 1 GOP，比对输出 shape 与差异。"""
    import onnxruntime as ort
    gop = pool[0]
    with torch.inference_mode():
        c_t, i_t = codec.encode(model, gop)
    if not ENCODER_ONNX.exists():
        return dict(ok=False, reason="encoder.onnx missing")
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(str(ENCODER_ONNX), so, providers=["CPUExecutionProvider"])
    outs = sess.run(None, {sess.get_inputs()[0].name: gop.numpy()})
    c_o, i_o = torch.from_numpy(outs[0]), torch.from_numpy(outs[1])
    dc = float((c_o - c_t).abs().max().item())
    di = float((i_o - i_t).abs().max().item())
    return dict(ok=(tuple(c_o.shape) == tuple(c_t.shape) and dc < 3e-3 and di < 3e-3),
                common_shape=list(c_o.shape), ind_shape=list(i_o.shape),
                max_abs_diff_common=round(dc, 8), max_abs_diff_ind=round(di, 8))


def stage_breakdown(model, pool):
    """双端耗时拆账：发送端 encode+compress+rs_encode；接收端 rs_recover+decompress+decode。"""
    import zlib
    import onnxruntime as ort
    sys.path.insert(0, str(S1 / "sub3_fec_adapt"))
    sys.path.insert(0, str(C.TRAINED))
    import rs_fec as R
    import best_entropy_v2 as E
    from adaptive.packets import pack

    gop = pool[0]
    # --- 发送端 ---
    with torch.inference_mode():
        c_out, i_out = codec.encode(model, gop)
    codes_c, _ = C.quantize_experimental(c_out, BITS)
    codes_i, _ = C.quantize_experimental(i_out, BITS)
    common_bytes = pack(codes_c.numpy(), BITS)

    # encode 计时（ORT intra8 代表部署档）
    so_e = ort.SessionOptions()
    so_e.intra_op_num_threads = 8
    so_e.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_e = ort.InferenceSession(str(ENCODER_ONNX), so_e, providers=["CPUExecutionProvider"])
    ein = sess_e.get_inputs()[0].name
    arr = gop.numpy()
    for _ in range(3):
        sess_e.run(None, {ein: arr})
    t = time.perf_counter()
    for _ in range(50):
        sess_e.run(None, {ein: arr})
    t_enc = (time.perf_counter() - t) / 50 * 1000

    # compress 计时（TemporalDelta_U8_Zstd）
    t = time.perf_counter()
    for _ in range(50):
        E.compress_codes(codes_c.numpy(), codes_i.numpy(), b"\x00" * 18, E.DEFAULT_SCHEME)
    t_comp = (time.perf_counter() - t) / 50 * 1000

    # rs_encode 计时（m=2）
    t = time.perf_counter()
    for _ in range(50):
        R.rs_encode(common_bytes, 2)
    t_rse = (time.perf_counter() - t) / 50 * 1000

    # --- 接收端 ---
    comp = None
    _, cs, ix = E.compress_codes(codes_c.numpy(), codes_i.numpy(), b"\x00" * 18, E.DEFAULT_SCHEME)
    t = time.perf_counter()
    for _ in range(50):
        E.decompress_codes(cs, ix, codes_c.shape, codes_i.shape, E.DEFAULT_SCHEME)
    t_decomp = (time.perf_counter() - t) / 50 * 1000

    shards = list(R.split_data(common_bytes, 4))
    parity = R.rs_encode(common_bytes, 2)
    shares = {0: shards[0], 1: shards[1], 2: shards[2], 4: parity[4], 5: parity[5]}
    t = time.perf_counter()
    for _ in range(50):
        R.rs_decode(dict(shares), total=6)
    t_rsd = (time.perf_counter() - t) / 50 * 1000

    # tensor build：dequant + build_branch 全通道
    order = list(range(codes_i.shape[2]))
    t = time.perf_counter()
    for _ in range(50):
        C.build_branch(codes_i, order, codes_i.shape[2], BITS)
    t_tb = (time.perf_counter() - t) / 50 * 1000

    # decode（ORT intra16, decoder.onnx）
    so_d = ort.SessionOptions()
    so_d.intra_op_num_threads = 16
    so_d.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_d = ort.InferenceSession(str(DECODER_ONNX), so_d, providers=["CPUExecutionProvider"])
    branch = C.build_branch(codes_i, order, codes_i.shape[2], BITS)
    cq_np, br_np = C.dequant_neutral(codes_c, BITS).numpy(), branch.numpy()
    for _ in range(3):
        sess_d.run(None, {"common": cq_np, "individual": br_np})
    t = time.perf_counter()
    for _ in range(50):
        sess_d.run(None, {"common": cq_np, "individual": br_np})
    t_decode = (time.perf_counter() - t) / 50 * 1000

    # 每帧口径：这些是按 GOP 粒度测的，除以 4 得每帧
    send_ms = (t_enc + t_comp + t_rse) / 4.0
    recv_ms = (t_rsd + t_decomp + t_tb + t_decode) / 4.0
    return dict(
        note="GOP 粒度测得后 /4 为单帧；encode/decode 为 ORT，compress=Zstd，RS(4,4+2)",
        sender=dict(encode_ms_per_frame=round(t_enc / 4, 3),
                    compress_ms_per_frame=round(t_comp / 4, 3),
                    rs_encode_ms_per_frame=round(t_rse / 4, 3),
                    total_ms_per_frame=round(send_ms, 3),
                    within_41_67ms=bool(send_ms <= REALTIME_MS)),
        receiver=dict(rs_recover_ms_per_frame=round(t_rsd / 4, 3),
                      decompress_ms_per_frame=round(t_decomp / 4, 3),
                      tensor_build_ms_per_frame=round(t_tb / 4, 3),
                      decode_ms_per_frame=round(t_decode / 4, 3),
                      total_ms_per_frame=round(recv_ms, 3),
                      within_41_67ms=bool(recv_ms <= REALTIME_MS)),
        bottleneck="解码网络仍是主要耗时项" if t_decode > max(t_enc, t_comp, t_rse, t_rsd) else "编码端为主",
        lpips="NA",
    )


def main():
    t0 = time.perf_counter()
    load0 = get_cpu_load()
    torch.manual_seed(0)
    model = C.build_model()
    pool = load_real_gops()
    res = dict(
        agent="main-r3-b1", created_at="2026-12-12",
        evidence_kind="b1_exclusive_encoder_speed_and_dual_end_breakdown",
        status="MEASURED_exclusive_low_load",
        cpu_load_start=load0,
        realtime_line_ms=REALTIME_MS,
        n_warm_gop=N_WARM_GOP, n_run_gop=N_RUN_GOP,
        n_real_gop_pool=len(pool),
        encoder_onnx=str(ENCODER_ONNX), encoder_onnx_exists=ENCODER_ONNX.exists(),
        limit="CPU only; exclusive run after phase A; weights unchanged; LPIPS=NA",
    )
    sm = smoke(model, pool)
    res["smoke"] = sm
    print("[B1] smoke", sm, flush=True)
    if not sm.get("ok"):
        RESULTS.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(f"smoke failed: {sm}")

    torch_enc = bench_torch_encode(model, pool, threads=8)
    res["pytorch_encode"] = torch_enc
    print("[B1] torch encode", torch_enc, flush=True)

    ort_results = {}
    for intra in (6, 8, 12, 16):
        r = bench_ort_encode(pool, intra, inter=2, mode="SEQUENTIAL")
        ort_results[f"intra{intra}_inter2_SEQUENTIAL"] = r
        print(f"[B1] ort intra{intra}: mean={r.get('mean_ms')} on_time={r.get('on_time_ratio')}", flush=True)
    res["ort_encode"] = ort_results
    valid = [(k, v) for k, v in ort_results.items() if v.get("mean_ms")]
    if valid:
        bk = min(valid, key=lambda kv: kv[1]["mean_ms"])
        res["best_ort_encode_by_mean"] = dict(key=bk[0], **bk[1])

    res["stage_breakdown"] = stage_breakdown(model, pool)
    print("[B1] breakdown", res["stage_breakdown"], flush=True)

    res["cpu_load_end"] = get_cpu_load()
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    RESULTS.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[B1] DONE", flush=True)


if __name__ == "__main__":
    main()
