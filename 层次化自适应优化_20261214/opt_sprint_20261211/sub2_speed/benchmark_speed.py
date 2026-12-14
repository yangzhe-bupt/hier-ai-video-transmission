"""子Agent2：ONNX Runtime / OpenVINO 推理引擎单帧解码基准 + 精度 + deadline。

铁律：
- 先 1 GOP 烟雾测试（导出的 decoder.onnx 能加载、输出 shape 对、与 PyTorch 对齐），通过才全量。
- 只用 4 个独立视频（reference/sample/Johnny/FourPeople），check.mp4 禁用。
- 缺失通道填中性 0（复用 C.build_branch）；模型确定性，无伪造 seed；LPIPS=NA。
- 所有产物写 sub2_speed/，桌面目录只读。

口径说明：
- 模型最小推理粒度是 1 GOP（4 帧，输入 common[1,1,120,8,8]+individual[1,4,144,4,4]）。
- "单帧耗时" = 一次 GOP 解码耗时 / 4。每个配置 warm 5 次 GOP，采集 20 个 GOP 样本，
  得到 20 个单帧样本，取均值与 p95。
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
SCRIPTS = Path("E:/PING_6G_AI_Codec_20261209/overnight_iter_20261210/scripts")
sys.path.insert(0, str(SCRIPTS))
import common as C  # noqa: E402
from export_decoder_onnx import DecodeWrap  # noqa: E402

BITS = 3
BASELINE_MS = 54.11
REALTIME_MS = 41.67
ONNX_PATH = HERE / "decoder.onnx"
IR_DIR = HERE / "decoder_ir"
RESULTS = HERE / "bench_results.json"


def load_bench_inputs():
    """从只读缓存取 4 视频 × 3 GOP 的 (cq, branch)，不重新编码。"""
    cache_dir = C.BASE / "data/cache"
    data = {}
    for v in C.VIDEOS:
        entries = []
        for g in range(3):
            p = cache_dir / f"{v}_g{g}.pt"
            e = torch.load(p, weights_only=False, map_location="cpu")
            cq = e["cq"][BITS]
            icodes = e["icodes"][BITS]
            order = list(range(icodes.shape[2]))  # 全通道，A 档
            branch = C.build_branch(icodes, order, icodes.shape[2], BITS)
            entries.append(dict(cq=cq, branch=branch, gop=e["gop"], actual=e["actual"]))
        data[v] = entries
    return data


def smoke_test(data):
    """导出模型烟雾：ORT 能加载、输出 shape 对、与 PyTorch 逐元素接近。"""
    import onnxruntime as ort
    e = data["reference"][0]
    cq_np = e["cq"].numpy()
    br_np = e["branch"].numpy()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"common": cq_np, "individual": br_np})[0]
    if out.shape != (1, 4, 3, 256, 256):
        return dict(ok=False, error=f"bad output shape {out.shape}")
    model = C.build_model()
    with torch.inference_mode():
        ref = DecodeWrap(model)(e["cq"], e["branch"]).numpy()
    mae = float(np.abs(out - ref).mean())
    mx = float(np.abs(out - ref).max())
    ok = mae < 5e-3
    return dict(ok=ok, out_shape=list(out.shape), mae=mae, max_abs_diff=mx,
                note="onnx fp32 vs pytorch fp32; mae<5e-3 gate")


def time_ort(data, n_warm, n_run, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])
    # 轮换 4 个视频的 GOP，避免单一输入缓存偏差
    pool = [(e["cq"].numpy(), e["branch"].numpy()) for v in data for e in data[v]]
    for i in range(n_warm):
        c, b = pool[i % len(pool)]
        sess.run(None, {"common": c, "individual": b})
    per_frame = []
    for i in range(n_run):
        c, b = pool[i % len(pool)]
        t = time.perf_counter()
        sess.run(None, {"common": c, "individual": b})
        per_frame.append((time.perf_counter() - t) * 1000.0 / 4.0)
    arr = np.array(per_frame)
    return dict(mean_ms=round(float(arr.mean()), 3),
                p95_ms=round(float(np.percentile(arr, 95)), 3),
                samples=len(per_frame), threads=threads)


def time_openvino(data, n_warm, n_run, precision="f32"):
    """直编 ONNX（IR 文件会丢精度）+ f32 hint 保证无损。

    默认 bf16 会引入 ~1e-3 MAE（PSNR 偏差 0.008dB > 1e-4），故强制 f32。
    但 f32 下 OpenVINO 比 ORT 慢，仅作为如实记录的候选。
    """
    import openvino as ov
    core = ov.Core()
    IR_DIR.mkdir(parents=True, exist_ok=True)
    ov_model = ov.convert_model(str(ONNX_PATH))
    xml = IR_DIR / "decoder.xml"
    binp = IR_DIR / "decoder.bin"
    ov.save_model(ov_model, str(xml))  # IR 产物保留（任务书要求），但推理用直编 f32
    cfg = {"PERFORMANCE_HINT": "LATENCY"}
    if precision == "f32":
        cfg["INFERENCE_PRECISION_HINT"] = "f32"
    compiled = core.compile_model(str(ONNX_PATH), "CPU", cfg)
    pool = [(e["cq"].numpy(), e["branch"].numpy()) for v in data for e in data[v]]
    for i in range(n_warm):
        c, b = pool[i % len(pool)]
        compiled({"common": c, "individual": b})
    per_frame = []
    for i in range(n_run):
        c, b = pool[i % len(pool)]
        t = time.perf_counter()
        compiled({"common": c, "individual": b})
        per_frame.append((time.perf_counter() - t) * 1000.0 / 4.0)
    arr = np.array(per_frame)
    return dict(mean_ms=round(float(arr.mean()), 3),
                p95_ms=round(float(np.percentile(arr, 95)), 3),
                samples=len(per_frame), perf_hint="LATENCY",
                precision_hint=precision,
                note="IR saved to disk; inference compiles ONNX directly with f32 hint (bf16 default breaks lossless)",
                ir_xml=str(xml), ir_bin=str(binp))


def accuracy_and_deadline(data, engine_kind, threads=4):
    """最快引擎 vs PyTorch：4 视频逐帧 PSNR/SSIM 差值 + deadline=41.67ms 埋点。"""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = threads
    if engine_kind == "ort":
        sess = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])
        def run(c, b):
            return sess.run(None, {"common": c, "individual": b})[0]
    else:
        import openvino as ov
        core = ov.Core()
        compiled = core.compile_model(str(ONNX_PATH), "CPU",
                                      {"PERFORMANCE_HINT": "LATENCY",
                                       "INFERENCE_PRECISION_HINT": "f32"})
        def run(c, b):
            return compiled({"common": c, "individual": b})[compiled.output(0)]

    model = C.build_model()
    wrap = DecodeWrap(model).eval()
    torch.set_num_threads(threads)
    psnr_deltas, ssim_deltas, abs_diffs = [], [], []
    on_time, total = 0, 0
    frame_times = []
    per_video = {}
    with torch.inference_mode():
        for v in data:
            vp, vs, vt = [], [], 0
            for e in data[v]:
                cq, br, gop = e["cq"], e["branch"], e["gop"]
                ref = wrap(cq, br).numpy()
                # deadline 计时：先 warm 再取 3 次中位数，稳态 GOP 耗时/4 作为逐帧耗时
                for _ in range(2):
                    run(cq.numpy(), br.numpy())
                gms_list = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    out = run(cq.numpy(), br.numpy())
                    gms_list.append((time.perf_counter() - t0) * 1000.0)
                gms = float(np.median(gms_list))
                for t in range(4):
                    ft = gms / 4.0
                    frame_times.append(ft)
                    total += 1
                    if ft <= REALTIME_MS:
                        on_time += 1
                a, b = torch.from_numpy(out), torch.from_numpy(ref)
                abs_diffs.append(float((a - b).abs().max().item()))
                for t in range(4):
                    pr = C.psnr(b[0, t], gop[0, t])
                    po = C.psnr(a[0, t], gop[0, t])
                    sr = float(C.ssim(b[0, t], gop[0, t]))
                    so_ = float(C.ssim(a[0, t], gop[0, t]))
                    dp = abs(po - pr)
                    ds = abs(so_ - sr)
                    psnr_deltas.append(dp)
                    ssim_deltas.append(ds)
                    vp.append(dp); vs.append(ds); vt += 1
            per_video[v] = dict(n_frames=vt,
                                psnr_delta_max=round(max(vp), 9),
                                ssim_delta_max=round(max(vs), 9))
    return dict(
        engine=engine_kind,
        psnr_delta_max_db=round(max(psnr_deltas), 9),
        psnr_delta_mean_db=round(float(np.mean(psnr_deltas)), 9),
        ssim_delta_max=round(max(ssim_deltas), 9),
        max_abs_diff=round(max(abs_diffs), 9),
        n_frames=total,
        on_time_frames=on_time,
        on_time_ratio=round(on_time / total, 4),
        frame_time_mean_ms=round(float(np.mean(frame_times)), 3),
        frame_time_p95_ms=round(float(np.percentile(frame_times, 95)), 3),
        deadline_ms=REALTIME_MS,
        per_video=per_video,
        lpips="NA",
    )


def main():
    t0 = time.perf_counter()
    results = dict(evidence_kind="sub2_speed_inference_engine",
                   baseline_ms_per_frame=BASELINE_MS, realtime_line_ms=REALTIME_MS,
                   bits=BITS, onnx_path=str(ONNX_PATH),
                   limit="single CPU platform; model weights unchanged; LPIPS=NA",
                   smoke={}, engines={}, accuracy={})
    data = load_bench_inputs()
    print("[BENCH] inputs loaded", flush=True)

    # 门禁：1 GOP 烟雾
    sm = smoke_test(data)
    results["smoke"] = sm
    print("[BENCH] smoke:", sm, flush=True)
    if not sm.get("ok"):
        C.dump_json(HERE / "bench_results.json", results)
        raise RuntimeError(f"smoke failed: {sm}")

    # ORT threads 2/4/8
    for nt in (2, 4, 8):
        r = time_ort(data, n_warm=5, n_run=20, threads=nt)
        r["speedup_vs_54_11"] = round(BASELINE_MS / r["mean_ms"], 3)
        results["engines"][f"ort_t{nt}"] = r
        print(f"[BENCH] ort_t{nt}: {r}", flush=True)

    # OpenVINO IR + LATENCY
    try:
        ov_r = time_openvino(data, n_warm=5, n_run=20)
        ov_r["speedup_vs_54_11"] = round(BASELINE_MS / ov_r["mean_ms"], 3)
        results["engines"]["openvino_latency"] = ov_r
        print("[BENCH] openvino:", ov_r, flush=True)
    except Exception as ex:
        results["engines"]["openvino_latency"] = dict(status="failed", error=str(ex)[:300])
        print("[BENCH] openvino FAILED:", str(ex)[:200], flush=True)

    # 选最快 mean_ms
    valid = {k: v for k, v in results["engines"].items() if v.get("mean_ms")}
    best_k = min(valid, key=lambda k: valid[k]["mean_ms"])
    best = valid[best_k]
    results["best_engine"] = best_k
    results["best_mean_ms"] = best["mean_ms"]
    print(f"[BENCH] best={best_k} {best['mean_ms']}ms", flush=True)

    # 精度 + deadline：用最快引擎
    kind = "openvino" if best_k.startswith("openvino") else "ort"
    thr = int(best_k.replace("ort_t", "")) if kind == "ort" else 4
    acc = accuracy_and_deadline(data, kind, thr)
    results["accuracy"] = acc
    print("[BENCH] accuracy:", json.dumps(acc, ensure_ascii=False)[:600], flush=True)

    results["elapsed_s"] = round(time.perf_counter() - t0, 1)
    C.dump_json(HERE / "bench_results.json", results)
    print("[BENCH] done", flush=True)


if __name__ == "__main__":
    main()
