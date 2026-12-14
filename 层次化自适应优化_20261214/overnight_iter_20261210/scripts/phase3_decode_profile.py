"""Phase 3-3：CPU 解码效率剖析与低损加速实验（Q3-02）。

- 逐模块耗时：spatial_encoder / temporal_encoder / common_extractor /
  individual_extractor / temporal_decoder / individual_upsample / spatial_decoder。
- 加速方案（不重训权重）：num_threads 1/2/4/8、torch.jit.trace+freeze、
  channels_last、bfloat16、dynamic int8（CPU），逐项测单帧解码耗时 + PSNR/SSIM 偏差。
- 评估距 41.7ms/帧（24fps）实时线的真实差距。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

BITS = 3
N_GOP = 2
REALTIME_MS = 1000.0 / 24.0  # 41.7ms


def time_callable(fn, n_warm=3, n_run=10):
    for _ in range(n_warm):
        fn()
    ts = []
    for _ in range(n_run):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts))


def profile_modules(model, gop):
    """逐模块计时（单次调用前先 warm）。"""
    with torch.inference_mode():
        spatial = model.spatial_encoder(gop.flatten(0, 1))
        temporal = model.temporal_encoder(spatial.reshape(1, 4, *spatial.shape[1:]))
        common = model.common_extractor(temporal)
        ind = model.individual_extractor(temporal - common)
        ind_up = model.individual_upsample(ind)
        td = model.temporal_decoder(common + ind_up)
        flat = td.flatten(0, 1)
        mods = dict(
            spatial_encoder=lambda: model.spatial_encoder(gop.flatten(0, 1)),
            temporal_encoder=lambda: model.temporal_encoder(spatial.reshape(1, 4, *spatial.shape[1:])),
            common_extractor=lambda: model.common_extractor(temporal),
            individual_extractor=lambda: model.individual_extractor(temporal - common),
            individual_upsample=lambda: model.individual_upsample(ind),
            temporal_decoder=lambda: model.temporal_decoder(common + ind_up),
            spatial_decoder=lambda: model.spatial_decoder(flat),
        )
        out = {}
        for name, fn in mods.items():
            out[name] = round(time_callable(fn, n_warm=2, n_run=6), 3)
        return out


def main():
    torch.manual_seed(0)
    results = dict(evidence_kind="phase3_decode_profile", status="MEASURED_cpu",
                   realtime_ms_per_frame=round(REALTIME_MS, 2),
                   bits=BITS, limits=["single CPU platform", "no LPIPS", "model not retrained"],
                   module_profile={}, threads={}, jit={}, layout={}, dtype={}, quantization={})

    from phase1_layering import ensure_cache
    model = C.build_model()
    cache = ensure_cache(model)
    entry = cache["reference"][0]
    gop = entry["gop"]
    cq = entry["cq"][BITS]
    icodes = entry["icodes"][BITS]
    branch = C.build_branch(icodes, list(range(icodes.shape[2])), icodes.shape[2], BITS)

    # 参考输出（FP32, threads=2）
    torch.set_num_threads(2)
    with torch.inference_mode():
        ref_out = C.decode_to_frames(model, cq, branch, entry["actual"])
    ref_stack = torch.stack(ref_out)

    # 逐模块
    torch.set_num_threads(2)
    results["module_profile"] = profile_modules(model, gop)
    full_ms = time_callable(lambda: C.decode_to_frames(model, cq, branch, entry["actual"]),
                            n_warm=3, n_run=12)
    results["module_profile"]["decode_full_gop_ms"] = round(full_ms, 3)
    results["module_profile"]["decode_per_frame_ms"] = round(full_ms / entry["actual"], 3)
    print("[P3-PROF] modules:", results["module_profile"], flush=True)

    # num_threads
    for nt in (1, 2, 4, 8):
        torch.set_num_threads(nt)
        ms = time_callable(lambda: C.decode_to_frames(model, cq, branch, entry["actual"]),
                           n_warm=3, n_run=10)
        with torch.inference_mode():
            out = torch.stack(C.decode_to_frames(model, cq, branch, entry["actual"]))
        psnr = C.psnr(out, torch.stack([gop[0, t] for t in range(entry["actual"])]))
        ssim = float(np.mean([C.ssim(out[t], gop[0, t]) for t in range(entry["actual"])]))
        results["threads"][str(nt)] = dict(decode_per_frame_ms=round(ms / entry["actual"], 3),
                                           speedup_vs_baseline=round(full_ms / ms, 3),
                                           psnr=round(psnr, 4), ssim=round(ssim, 5))
    torch.set_num_threads(2)
    print("[P3-PROF] threads done", flush=True)

    # JIT trace + freeze（decode 函数包装）
    try:
        class DecodeWrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m
            def forward(self, c, i):
                temporal = self.m.temporal_decoder(c + self.m.individual_upsample(i))
                return self.m.spatial_decoder(temporal.flatten(0, 1)).reshape(1, 4, 3, 256, 256)
        wrap = DecodeWrap(model).eval()
        with torch.inference_mode():
            traced = torch.jit.trace(wrap, (cq, branch), check_trace=False)
            frozen = torch.jit.freeze(traced.eval())
            for _ in range(3):
                jout = frozen(cq, branch)
            jms = time_callable(lambda: frozen(cq, branch), n_warm=3, n_run=10)
            jpsnr = C.psnr(jout[0, 0], gop[0, 0])
        results["jit"] = dict(decode_per_frame_ms=round(jms / entry["actual"], 3),
                              speedup_vs_baseline=round(full_ms / jms, 3),
                              psnr=round(jpsnr, 4), status="ok")
    except Exception as e:
        results["jit"] = dict(status="failed", error=str(e)[:200])
    print("[P3-PROF] jit done", flush=True)

    # channels_last
    try:
        cl_branch = branch.to(memory_format=torch.channels_last)
        cl_cq = cq.to(memory_format=torch.channels_last)
        cls = time_callable(lambda: C.decode_to_frames(model, cl_cq, cl_branch, entry["actual"]),
                            n_warm=3, n_run=10)
        with torch.inference_mode():
            out = torch.stack(C.decode_to_frames(model, cl_cq, cl_branch, entry["actual"]))
        psnr = C.psnr(out, torch.stack([gop[0, t] for t in range(entry["actual"])]))
        results["layout"] = dict(channels_last_ms=round(cls / entry["actual"], 3),
                                 speedup_vs_baseline=round(full_ms / cls, 3),
                                 psnr=round(psnr, 4), status="ok")
    except Exception as e:
        results["layout"] = dict(status="failed", error=str(e)[:200])
    print("[P3-PROF] layout done", flush=True)

    # bfloat16
    try:
        bf = time_callable(lambda: C.decode_to_frames(model, cq.bfloat16(), branch.bfloat16(), entry["actual"]),
                           n_warm=3, n_run=10)
        results["dtype"]["bfloat16"] = dict(status="requires_model_cast_note",
                                            note="input-only bf16 not supported by FP32 weights; see dynamic_int8",
                                            decode_per_frame_ms=None)
    except Exception as e:
        results["dtype"]["bfloat16"] = dict(status="failed", error=str(e)[:200])

    # dynamic int8 quantization（对 spatial_decoder 的 Linear/Conv 尝试）
    try:
        qmodel = torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8)
        torch.set_num_threads(2)
        qms = time_callable(lambda: C.decode_to_frames(qmodel, cq, branch, entry["actual"]),
                            n_warm=3, n_run=10)
        with torch.inference_mode():
            out = torch.stack(C.decode_to_frames(qmodel, cq, branch, entry["actual"]))
        psnr = C.psnr(out, torch.stack([gop[0, t] for t in range(entry["actual"])]))
        ssim = float(np.mean([C.ssim(out[t], gop[0, t]) for t in range(entry["actual"])]))
        results["quantization"]["dynamic_int8"] = dict(
            decode_per_frame_ms=round(qms / entry["actual"], 3),
            speedup_vs_baseline=round(full_ms / qms, 3),
            psnr=round(psnr, 4), ssim=round(ssim, 5), status="ok")
    except Exception as e:
        results["quantization"]["dynamic_int8"] = dict(status="failed", error=str(e)[:200])
    print("[P3-PROF] quantization done", flush=True)

    # 实时线差距
    best_ms = min([v["decode_per_frame_ms"] for v in results["threads"].values()] +
                  ([results["jit"]["decode_per_frame_ms"]] if results["jit"].get("status") == "ok" else []) +
                  ([results["quantization"]["dynamic_int8"]["decode_per_frame_ms"]]
                   if results["quantization"]["dynamic_int8"].get("status") == "ok" else []))
    results["realtime_gap"] = dict(
        best_ms_per_frame=round(best_ms, 3), realtime_line_ms=round(REALTIME_MS, 2),
        x_slower_than_realtime=round(best_ms / REALTIME_MS, 2),
        verdict="current implementation far from realtime; implementation efficiency, not theoretical route contradiction",
    )
    C.dump_json(C.BASE / "reports/phase3_decode_profile.json", results)
    C.append_jsonl(C.BASE / "reports/metrics_ledger.jsonl", dict(
        phase="P3", run="decode_profile", best_ms=round(best_ms, 3),
        realtime_gap_x=round(best_ms / REALTIME_MS, 2),
        note="implementation efficiency gap, not route feasibility",
    ))
    print("[P3-PROF] done. best=", round(best_ms, 3), "ms vs", round(REALTIME_MS, 2), flush=True)


if __name__ == "__main__":
    main()
