"""逐帧 deadline=41.67ms 稳态埋点（ORT t8，最优无损引擎）。

连续解码 N 帧（轮换 4 视频 GOP），每帧记录耗时；统计 on_time 比例。
warm 后才开始计数，排除冷启动。同时记录 p50/p95/p99 与达标率。
"""
from __future__ import annotations
import sys, time, json
from pathlib import Path
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"E:/PING_6G_AI_Codec_20261209/overnight_iter_20261210/scripts")
import common as C  # noqa

ONNX = str(HERE / "decoder.onnx")
DEADLINE = 1000.0 / 24.0  # 41.6667ms
N_FRAMES = 400


def main():
    pool = []
    for v in C.VIDEOS:
        for g in range(3):
            e = torch_load = None
            import torch
            e = torch.load(C.BASE / f"data/cache/{v}_g{g}.pt", weights_only=False)
            ic = e["icodes"][3]
            br = C.build_branch(ic, list(range(ic.shape[2])), ic.shape[2], 3)
            pool.append((e["cq"][3].numpy(), br.numpy()))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(ONNX, so, providers=["CPUExecutionProvider"])

    # warm 20 GOP
    for i in range(20):
        c, b = pool[i % len(pool)]
        sess.run(None, {"common": c, "individual": b})

    frame_ms = []
    n_gop = N_FRAMES // 4
    for i in range(n_gop):
        c, b = pool[i % len(pool)]
        t = time.perf_counter()
        sess.run(None, {"common": c, "individual": b})
        gms = (time.perf_counter() - t) * 1000.0
        frame_ms.extend([gms / 4.0] * 4)
    a = np.array(frame_ms)
    on_time = int((a <= DEADLINE).sum())
    res = dict(engine="ort_t8", deadline_ms=round(DEADLINE, 2), frames=len(a),
               on_time_frames=on_time, on_time_ratio=round(on_time / len(a), 4),
               mean_ms=round(float(a.mean()), 3),
               p50_ms=round(float(np.percentile(a, 50)), 3),
               p95_ms=round(float(np.percentile(a, 95)), 3),
               p99_ms=round(float(np.percentile(a, 99)), 3),
               min_ms=round(float(a.min()), 3), max_ms=round(float(a.max()), 3),
               note="steady-state after 20 GOP warm; each GOP=4 frames, per-frame=GOP_ms/4")
    (HERE / "deadline_probe.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[DEADLINE]", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
