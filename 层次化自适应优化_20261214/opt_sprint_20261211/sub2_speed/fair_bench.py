"""同进程、同时间窗公平基准：PyTorch 基线 / ORT / OpenVINO 一次跑完。

目的：消除跨时段并发负载差异（sub3 全量实验在跑），所有引擎在同一负载下对比。
PyTorch 基线若仍接近 54.11ms，说明负载可控；否则记录实测负载下的相对加速比。
"""
from __future__ import annotations
import sys, time, json
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"E:/PING_6G_AI_Codec_20261209/overnight_iter_20261210/scripts")
sys.path.insert(0, str(HERE))
import common as C  # noqa

ONNX = str(HERE / "decoder.onnx")
N_WARM, N_RUN = 5, 24


def build_pool():
    pool = []
    for v in C.VIDEOS:
        for g in range(3):
            e = torch.load(C.BASE / f"data/cache/{v}_g{g}.pt", weights_only=False)
            ic = e["icodes"][3]
            br = C.build_branch(ic, list(range(ic.shape[2])), ic.shape[2], 3)
            pool.append((e["cq"][3], br))
    return pool


def bench(fn, pool, label):
    for i in range(N_WARM):
        c, b = pool[i % len(pool)]
        fn(c, b)
    ts = []
    for i in range(N_RUN):
        c, b = pool[i % len(pool)]
        t = time.perf_counter()
        fn(c, b)
        ts.append((time.perf_counter() - t) * 1000.0 / 4.0)
    a = np.array(ts)
    r = dict(mean=round(float(a.mean()), 3), p95=round(float(np.percentile(a, 95)), 3),
             min=round(float(a.min()), 3), median=round(float(np.median(a)), 3))
    print(f"[FAIR] {label:24s} mean={r['mean']:7.3f} p95={r['p95']:7.3f} min={r['min']:7.3f}", flush=True)
    return r


def main():
    pool = build_pool()
    npool = [(c.numpy(), b.numpy()) for c, b in pool]
    out = dict(n_warm=N_WARM, n_run=N_RUN, engines={})

    # 1. PyTorch 基线（threads=8）
    from export_decoder_onnx import DecodeWrap
    model = C.build_model().eval()
    wrap = DecodeWrap(model).eval()
    torch.set_num_threads(8)
    def pt(c, b):
        with torch.inference_mode():
            return wrap(c, b)
    out["engines"]["pytorch_t8"] = bench(pt, pool, "pytorch_t8")

    # 2. ORT
    import onnxruntime as ort
    for nt in (2, 4, 8):
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = nt
        sess = ort.InferenceSession(ONNX, so, providers=["CPUExecutionProvider"])
        def fn(c, b, _s=sess):
            return _s.run(None, {"common": c.numpy(), "individual": b.numpy()})
        out["engines"][f"ort_t{nt}"] = bench(fn, pool, f"ort_t{nt}")

    # 3. OpenVINO f32 + bf16
    import openvino as ov
    core = ov.Core()
    for prec, cfg in [("f32", {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"}),
                      ("default", {"PERFORMANCE_HINT": "LATENCY"})]:
        comp = core.compile_model(ONNX, "CPU", cfg)
        def fn(c, b, _c=comp):
            return _c({"common": c.numpy(), "individual": b.numpy()})
        out["engines"][f"openvino_{prec}"] = bench(fn, pool, f"openvino_{prec}")

    # 加速比（相对同进程 PyTorch 基线 与 冻结基线 54.11）
    ptm = out["engines"]["pytorch_t8"]["mean"]
    for k, v in out["engines"].items():
        v["speedup_vs_pt_same_run"] = round(ptm / v["mean"], 3)
        v["speedup_vs_54_11"] = round(54.11 / v["mean"], 3)
    out["pytorch_baseline_same_run_ms"] = ptm
    out["note"] = "same-process same-window; sub3_fec_adapt full experiment may load CPU"
    (HERE / "fair_bench.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[FAIR] done", flush=True)


if __name__ == "__main__":
    main()
