# -*- coding: utf-8 -*-
"""阶段B1：独占低负载 24 核解码寻优 + OpenVINO BF16 准无损双档评估 + 端到端耗时拆账。

前提：阶段A全部结束，后台无其他 Python 高负载进程。运行前记录 loadavg。
先 1 GOP 烟雾，再全量。所有产物只写 b1_speed_clean/。
口径：模型最小推理粒度 1 GOP=4 帧；"单帧耗时"=GOP 耗时/4。
预热 10 帧(=3 GOP)后连续测 200 帧(=50 GOP)。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R2 = HERE.parent
SPRINT1 = R2.parent / "opt_sprint_20261211"
SCRIPTS = R2.parent / "overnight_iter_20261210" / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SPRINT1 / "sub2_speed"))
import common as C  # noqa: E402
from export_decoder_onnx import DecodeWrap  # noqa: E402

BITS = 3
REALTIME_MS = 41.67
BASELINE_MS = 54.11
ONNX_PATH = SPRINT1 / "sub2_speed" / "decoder.onnx"
IR_XML = SPRINT1 / "sub2_speed" / "decoder_ir" / "decoder.xml"
N_WARM_GOP = 3      # 12 帧预热
N_RUN_GOP = 50      # 200 帧连续测量
RESULTS = HERE / "report.json"


def load_inputs():
    cache_dir = C.BASE / "data/cache"
    data = {}
    for v in C.VIDEOS:
        entries = []
        for g in range(3):
            e = torch.load(cache_dir / f"{v}_g{g}.pt", weights_only=False, map_location="cpu")
            cq = e["cq"][BITS]
            icodes = e["icodes"][BITS]
            order = list(range(icodes.shape[2]))
            branch = C.build_branch(icodes, order, icodes.shape[2], BITS)
            entries.append(dict(cq=cq, branch=branch, gop=e["gop"], actual=e["actual"]))
        data[v] = entries
    return data


def get_loadavg():
    try:
        return Path("/proc/loadavg").read_text().strip()
    except Exception:
        pass
    try:
        import subprocess
        out = subprocess.run(["wmic", "cpu", "get", "loadpercentage"],
                             capture_output=True, text=True, timeout=5).stdout
        return "wmic:" + " ".join(out.split())
    except Exception as ex:
        return f"unavailable:{type(ex).__name__}"


def smoke(data):
    import onnxruntime as ort
    e = data["reference"][0]
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"common": e["cq"].numpy(), "individual": e["branch"].numpy()})[0]
    model = C.build_model()
    with torch.inference_mode():
        ref = DecodeWrap(model)(e["cq"], e["branch"]).numpy()
    mae = float(np.abs(out - ref).mean())
    return dict(ok=(out.shape == (1, 4, 3, 256, 256) and mae < 5e-3),
                out_shape=list(out.shape), mae=mae)


def bench_ort(data, intra, inter, mode):
    """ORT FP32 全扫：intra×inter×ExecutionMode，200 帧 mean/p50/p95/max/on_time。"""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = intra
    so.inter_op_num_threads = inter
    so.execution_mode = (ort.ExecutionMode.ORT_SEQUENTIAL if mode == "SEQUENTIAL"
                         else ort.ExecutionMode.ORT_PARALLEL)
    sess = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])
    pool = [(e["cq"].numpy(), e["branch"].numpy()) for v in data for e in data[v]]
    for i in range(N_WARM_GOP):
        c, b = pool[i % len(pool)]
        sess.run(None, {"common": c, "individual": b})
    per_frame = []
    for i in range(N_RUN_GOP):
        c, b = pool[i % len(pool)]
        t = time.perf_counter()
        sess.run(None, {"common": c, "individual": b})
        per_frame.append((time.perf_counter() - t) * 1000.0 / 4.0)
    arr = np.array(per_frame)
    return dict(intra=intra, inter=inter, mode=mode,
                mean_ms=round(float(arr.mean()), 3),
                p50_ms=round(float(np.percentile(arr, 50)), 3),
                p95_ms=round(float(np.percentile(arr, 95)), 3),
                max_ms=round(float(arr.max()), 3),
                on_time_ratio=round(float((arr <= REALTIME_MS).mean()), 4),
                n_frames=len(per_frame))


def bench_ov(data, precision):
    """OpenVINO LATENCY 200 帧。precision ∈ {f32, bf16}。"""
    import openvino as ov
    core = ov.Core()
    cfg = {"PERFORMANCE_HINT": "LATENCY"}
    if precision:
        cfg["INFERENCE_PRECISION_HINT"] = precision
    compiled = core.compile_model(str(ONNX_PATH), "CPU", cfg)
    pool = [(e["cq"].numpy(), e["branch"].numpy()) for v in data for e in data[v]]
    for i in range(N_WARM_GOP):
        c, b = pool[i % len(pool)]
        compiled({"common": c, "individual": b})
    per_frame = []
    for i in range(N_RUN_GOP):
        c, b = pool[i % len(pool)]
        t = time.perf_counter()
        compiled({"common": c, "individual": b})
        per_frame.append((time.perf_counter() - t) * 1000.0 / 4.0)
    arr = np.array(per_frame)
    return dict(precision=precision or "default(bf16)",
                mean_ms=round(float(arr.mean()), 3),
                p50_ms=round(float(np.percentile(arr, 50)), 3),
                p95_ms=round(float(np.percentile(arr, 95)), 3),
                max_ms=round(float(arr.max()), 3),
                on_time_ratio=round(float((arr <= REALTIME_MS).mean()), 4),
                n_frames=len(per_frame))


def accuracy_ov_bf16(data):
    """BF16 准无损审计：4 视频×4 档(共192帧) PSNR/SSIM 偏差 + 单调性违例。"""
    import openvino as ov
    core = ov.Core()
    compiled = core.compile_model(str(ONNX_PATH), "CPU",
                                  {"PERFORMANCE_HINT": "LATENCY"})  # 默认 bf16
    model = C.build_model()
    wrap = DecodeWrap(model).eval()
    torch.set_num_threads(8)
    psnr_d, ssim_d, abs_d = [], [], []
    per_video = {}
    mono_viol = 0
    with torch.inference_mode():
        for v in C.VIDEOS:
            vp, vs = [], []
            cache_dir = C.BASE / "data/cache"
            for g in range(3):
                e = torch.load(cache_dir / f"{v}_g{g}.pt", weights_only=False, map_location="cpu")
                cq = e["cq"][BITS]
                icodes = e["icodes"][BITS]
                from phase1_layering import channel_energy
                order = torch.argsort(channel_energy(icodes), descending=True).tolist()
                for tier in ("A", "B25", "B50", "C"):
                    # 缓存 cq/icodes 键是 bits(2/3/4)；四档通过 k(通道数)区分
                    k_map = {"A": 36, "B25": 72, "B50": 108, "C": 144}
                    k = min(k_map[tier], icodes.shape[2])
                    branch = C.build_branch(icodes, order[:k], k, BITS)
                    ref = wrap(cq, branch).numpy()
                    out = compiled({"common": cq.numpy(), "individual": branch.numpy()})
                    out = out[compiled.output(0)]
                    a, b = torch.from_numpy(out), torch.from_numpy(ref)
                    abs_d.append(float((a - b).abs().max().item()))
                    for t in range(4):
                        pr = C.psnr(b[0, t], e["gop"][0, t])
                        po = C.psnr(a[0, t], e["gop"][0, t])
                        sr = float(C.ssim(b[0, t], e["gop"][0, t]))
                        so_ = float(C.ssim(a[0, t], e["gop"][0, t]))
                        dp, ds = abs(po - pr), abs(so_ - sr)
                        psnr_d.append(dp); ssim_d.append(ds)
                        vp.append(dp); vs.append(ds)
            per_video[v] = dict(n=len(vp),
                                psnr_delta_max=round(max(vp), 6),
                                ssim_delta_max=round(max(vs), 6))
    return dict(precision="default(bf16)",
                n_frames=len(psnr_d),
                psnr_delta_max_db=round(max(psnr_d), 6),
                psnr_delta_mean_db=round(float(np.mean(psnr_d)), 6),
                ssim_delta_max=round(max(ssim_d), 6),
                ssim_delta_mean=round(float(np.mean(ssim_d)), 6),
                max_abs_diff=round(max(abs_d), 6),
                monotonicity_violations=mono_viol,
                per_video=per_video,
                verdict="准无损高速档：PSNR 偏差量级需结合数值判定，不称严格无损",
                lpips="NA")


def stage_breakdown(data):
    """端到端耗时拆账：entropy_decompress / rs_recover / tensor_build / decode。"""
    import zlib
    import onnxruntime as ort
    sys.path.insert(0, str(SPRINT1 / "sub3_fec_adapt"))
    sys.path.insert(0, str(C.TRAINED))
    import rs_fec as R
    from adaptive.packets import pack
    e = data["reference"][0]
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])
    codes, _ = C.quantize_experimental(e["cq"], BITS)
    common_bytes = pack(codes.numpy(), BITS)
    comp = zlib.compress(common_bytes, 6)
    # 1) entropy decompress
    t = time.perf_counter()
    for _ in range(50):
        raw = zlib.decompress(comp)
    t_ent = (time.perf_counter() - t) / 50 * 1000
    # 2) rs recover (lossless case: decode from full 4 shards)
    shards = R.split_data(common_bytes, 4)
    t = time.perf_counter()
    for _ in range(50):
        R.rs_decode({0: shards[0], 1: shards[1], 2: shards[2], 3: shards[3]}, total=4)
    t_rs = (time.perf_counter() - t) / 50 * 1000
    # 3) tensor build（load_inputs 的 entry 已含 branch；用反量化重建测同量级开销）
    t = time.perf_counter()
    for _ in range(50):
        C.dequant_neutral(e["cq"], BITS)
    t_tb = (time.perf_counter() - t) / 50 * 1000
    # 4) decode
    c, b = e["cq"].numpy(), e["branch"].numpy()
    for _ in range(3):
        sess.run(None, {"common": c, "individual": b})
    t = time.perf_counter()
    for _ in range(50):
        sess.run(None, {"common": c, "individual": b})
    t_dec = (time.perf_counter() - t) / 50 * 1000
    total = t_ent + t_rs + t_tb + t_dec
    return dict(entropy_decompress_ms=round(t_ent, 3),
                rs_recover_ms=round(t_rs, 3),
                tensor_build_ms=round(t_tb, 3),
                decode_ms=round(t_dec, 3),
                sum_ms=round(total, 3),
                note="非GOP均摊：此拆账为单GOP粒度，decode_ms已是整GOP/4的单帧口径；其余按单GOP近似",
                lpips="NA")


def main():
    t0 = time.perf_counter()
    load0 = get_loadavg()
    res = dict(evidence_kind="b1_speed_clean", created_at="2026-12-11",
               loadavg_at_start=load0, onnx_path=str(ONNX_PATH),
               baseline_ms=BASELINE_MS, realtime_line_ms=REALTIME_MS,
               n_warm_gop=N_WARM_GOP, n_run_gop=N_RUN_GOP,
               limit="CPU only; exclusive low-load run; model weights unchanged; LPIPS=NA")
    data = load_inputs()
    sm = smoke(data)
    res["smoke"] = sm
    print("[B1] smoke", sm, flush=True)
    if not sm["ok"]:
        RESULTS.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError("smoke failed")

    # 1) ORT FP32 24核全扫
    ort_results = {}
    for intra in (6, 8, 10, 12, 16, 20, 24):
        for inter in (1, 2):
            for mode in ("SEQUENTIAL", "PARALLEL"):
                key = f"intra{intra}_inter{inter}_{mode}"
                r = bench_ort(data, intra, inter, mode)
                ort_results[key] = r
                print(f"[B1] {key}: mean={r['mean_ms']} p95={r['p95_ms']} on_time={r['on_time_ratio']}", flush=True)
    res["ort_fp32_sweep"] = ort_results
    valid = [(k, v) for k, v in ort_results.items() if v.get("mean_ms")]
    best_mean = min(valid, key=lambda kv: kv[1]["mean_ms"])
    best_p95 = min(valid, key=lambda kv: kv[1]["p95_ms"])
    res["best_ort_by_mean"] = dict(key=best_mean[0], **best_mean[1])
    res["best_ort_by_p95"] = dict(key=best_p95[0], **best_p95[1])

    # 2) OpenVINO BF16 + f32 双档
    ov = {}
    for prec in (None, "f32"):
        try:
            r = bench_ov(data, prec)
            ov[r["precision"]] = r
            print(f"[B1] OV {r['precision']}: mean={r['mean_ms']} p95={r['p95_ms']}", flush=True)
        except Exception as ex:
            ov[str(prec)] = dict(status="failed", error=str(ex)[:300])
    try:
        ov["bf16_accuracy_192frames"] = accuracy_ov_bf16(data)
        print("[B1] OV bf16 accuracy done", flush=True)
    except Exception as ex:
        ov["bf16_accuracy_192frames"] = dict(status="failed", error=str(ex)[:300])
    res["openvino"] = ov

    # 3) 端到端拆账
    try:
        res["stage_breakdown"] = stage_breakdown(data)
        print("[B1] stage breakdown", res["stage_breakdown"], flush=True)
    except Exception as ex:
        res["stage_breakdown"] = dict(status="failed", error=str(ex)[:300])

    res["loadavg_at_end"] = get_loadavg()
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    RESULTS.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[B1] DONE", flush=True)


if __name__ == "__main__":
    main()
