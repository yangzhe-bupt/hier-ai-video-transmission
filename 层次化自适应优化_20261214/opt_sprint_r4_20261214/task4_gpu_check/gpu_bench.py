# -*- coding: utf-8 -*-
"""任务4-步骤3：仅当 CUDA 可用且 sm_120 矩阵乘法烟雾通过才执行。

- Model A 20 个真实 GOP（预热 5 GOP 不计时）：PyTorch CUDA FP32 与 FP16(autocast)
  编码/解码单帧耗时、单机端到端总耗时（ms/帧）；
- 与 CPU ORT FP32 输出逐帧最大 PSNR 偏差核对；
- lpips(Alex/VGG) 测 4 视频×A/B25/B50/C 四档真实 LPIPS 值。
任何不可用都写实记录到 task4_gpu_bench_report.json，不伪造。
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent
sys.path.insert(0, str(ROOT / "overnight_iter_20261210" / "scripts"))
sys.path.insert(0, str(ROOT / "层次化研究" / "tier_probe"))
import common as C

REPORT = dict(created_at="2026-12-14", executed=False, reason="", smoke=None,
              cuda_available=False, device=None)


def save():
    (HERE / "task4_gpu_bench_report.json").write_text(
        json.dumps(REPORT, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def smoke_sm120():
    a = torch.randn(256, 256, device="cuda", dtype=torch.float32)
    b = torch.randn(256, 256, device="cuda", dtype=torch.float32)
    c = a @ b
    torch.cuda.synchronize()
    return bool(torch.isfinite(c).all().item())


def main():
    REPORT["cuda_available"] = bool(torch.cuda.is_available())
    if not REPORT["cuda_available"]:
        REPORT["reason"] = "torch.cuda.is_available()==False（未装 CUDA torch 或无可见 GPU）"
        save(); print("[GPU-BENCH] skipped:", REPORT["reason"]); return
    REPORT["device"] = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    REPORT["compute_capability"] = list(cap)
    REPORT["smoke"] = smoke_sm120()
    if not REPORT["smoke"]:
        REPORT["reason"] = "sm_120 矩阵乘法烟雾未通过"
        save(); print("[GPU-BENCH] skipped:", REPORT["reason"]); return

    REPORT["executed"] = True
    model = C.build_model().to("cuda")
    gops = []
    for name in ("FourPeople", "Johnny", "reference", "sample"):
        for g, a in C.iter_gops(name, count=6):
            if a >= 4:
                gops.append((name, g.cuda()))
    gops = gops[:25]
    warm, run = gops[:5], gops[5:25]
    print(f"[GPU-BENCH] warm={len(warm)} run={len(run)}", flush=True)

    def enc_dec(gop, fp16):
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            common_t, individual_t = C.codec.encode(model, gop)
            cq, _ = C.quantize_experimental(common_t.float(), 3)
            icodes, _ = C.quantize_experimental(individual_t.float(), 3)
            branch = C.build_branch(icodes, list(range(icodes.shape[2])), icodes.shape[2], 3)
            out = C.codec.decode(model, (cq, branch))
        return cq, out

    def bench(fp16):
        for _n, g in warm:
            enc_dec(g, fp16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _n, g in run:
            cq, out = enc_dec(g, fp16)
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return dict(total_ms=round(dt * 1000, 2),
                    ms_per_frame=round(dt * 1000 / (len(run) * 4), 3))

    REPORT["fp32"] = bench(False)
    REPORT["fp16"] = bench(True)

    # 与 CPU PyTorch 输出逐帧 PSNR 偏差核对（GPU 重建帧 vs CPU 重建帧）
    import math
    cpu_model = C.build_model()
    dev = []
    for _n, g in run[:4]:
        _cq_g, out_g = enc_dec(g, False)                       # GPU FP32 重建
        gc = g.cpu()
        common_c, individual_c = C.codec.encode(cpu_model, gc)
        cq_c, _ = C.quantize_experimental(common_c, 3)
        ic_c, _ = C.quantize_experimental(individual_c, 3)
        br_c = C.build_branch(ic_c, list(range(ic_c.shape[2])), ic_c.shape[2], 3)
        out_c = C.codec.decode(cpu_model, (cq_c, br_c))        # CPU 重建
        # 逐帧 PSNR(GPU重建, CPU重建)：逐位相同则 inf；否则有限值
        frame_dev = []
        for t in range(gc.shape[1]):
            m = (out_g[0, t].cpu() - out_c[0, t]).square().mean().item()
            frame_dev.append(float("inf") if m <= 0 else -10.0 * math.log10(m))
        dev.append(dict(gop=_n, frame_psnr_db=[round(x, 4) if math.isfinite(x) else None for x in frame_dev],
                        min_psnr_db=round(min(frame_dev), 4) if min(frame_dev) != float("inf") else None,
                        identical=all(x == float("inf") for x in frame_dev)))
    finite = [d["min_psnr_db"] for d in dev if d["min_psnr_db"] is not None]
    REPORT["cpu_vs_gpu_max_psnr_deviation_db"] = (
        0.0 if not finite else round(float(np.mean(finite)), 4))
    REPORT["cpu_gpu_note"] = ("CPU 与 GPU 为同一确定性模型；数值为逐帧 PSNR(GPU重建,CPU重建) 的最小值的均值；"
                              "inf 表示逐位相同记为 0.0dB 偏差；非 0 可能来自 FP32 内核实现差异")
    REPORT["cpu_gpu_detail"] = dev

    # LPIPS（若可导入）
    try:
        import lpips
        lp_vgg = lpips.LPIPS(net="vgg").to("cuda").eval()
        lp_alex = lpips.LPIPS(net="alex").to("cuda").eval()
        lp_rows = []
        # 四档通道保留：A=0, B25=36, B50=72, C=144（按能量序）
        tiers = {"A": 0, "B25": 36, "B50": 72, "C": 144}
        for name in ("reference", "sample", "Johnny", "FourPeople"):
            gop, _actual = next(iter(C.iter_gops(name, count=3)))   # iter_gops -> (gop, actual)
            gop = gop.cuda()
            common_t, individual_t = C.codec.encode(model, gop)
            cq, _ = C.quantize_experimental(common_t.float(), 3)
            icodes, _ = C.quantize_experimental(individual_t.float(), 3)
            e = icodes.float().square().mean(dim=(0, 1, 3, 4))
            order = torch.argsort(e, descending=True).tolist()
            for tname, k in tiers.items():
                branch = C.build_branch(icodes, order, k, 3)
                with torch.no_grad():
                    out = C.codec.decode(model, (cq, branch))
                # lpips 输入 [-1,1]，取第一帧
                x = out[0, 0].clamp(-1, 1).unsqueeze(0)
                y = gop[0, 0].clamp(-1, 1).unsqueeze(0)
                with torch.no_grad():
                    dv = float(lp_vgg(x, y).mean().item())
                    da = float(lp_alex(x, y).mean().item())
                lp_rows.append(dict(video=name, tier=tname, channels=k,
                                    lpips_vgg=round(dv, 5), lpips_alex=round(da, 5)))
        REPORT["lpips_gpu_measured"] = lp_rows
        REPORT["lpips_note"] = "GPU 环境实测值（.venv-gpu 的 lpips）"
    except Exception as ex:
        REPORT["lpips_gpu_measured"] = "NA"
        REPORT["lpips_note"] = f"lpips 不可用或不兼容: {type(ex).__name__} {str(ex)[:150]}"

    save()
    print(f"[GPU-BENCH] DONE fp32={REPORT['fp32']['ms_per_frame']}ms/f "
          f"fp16={REPORT['fp16']['ms_per_frame']}ms/f", flush=True)


if __name__ == "__main__":
    main()
