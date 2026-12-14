"""任务1：把 Model A 的 codec.encode(model, gop) 导出为静态 shape ONNX。

- 输入 gop [1,4,3,256,256]；输出 common [1,1,120,8,8] + individual [1,4,144,4,4]。
- opset17 / do_constant_folding=True / dynamo=False（legacy exporter，对齐 decoder.onnx 导出口径）。
- 用真实视频张量 tracing（zero 输入会固化依赖输入的分支）；不测速度，只验导出与精度。
- 精度校验：4 视频 ORT vs PyTorch 编码特征 max_abs_diff；接 decoder.onnx 验证重建 PSNR 偏差 <1e-4 dB。
- 所有产物只写本目录；桌面原始目录只读。
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import ctx

HERE = ctx.HERE
SHAPE_GOP = (1, 4, 3, 256, 256)
BITS = 3
N_PRECISION_GOP = 3  # 每视频取前 3 个真实 GOP 做编码特征精度校验


class EncodeWrap(torch.nn.Module):
    """完全对齐 adaptive/codec.py::encode 的推理路径，不动权重。"""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, gop):
        spatial = self.m.spatial_encoder(gop.flatten(0, 1))
        temporal = self.m.temporal_encoder(spatial.reshape(1, 4, *spatial.shape[1:]))
        common = self.m.common_extractor(temporal)
        individual = self.m.individual_extractor(temporal - common)
        return common, individual


def _psnr(a, b):
    m = (a - b).square().mean().item()
    return float("inf") if m <= 0 else -10.0 * math.log10(m)


def export():
    t0 = time.perf_counter()
    from onnx_patch import patch_relative_position_bias
    model = ctx.C.build_model()
    patch_report = patch_relative_position_bias()
    wrap = EncodeWrap(model).eval()

    # 真实视频张量 tracing：reference_g0 真实的 gop（非 zero）。
    entry = torch.load(ctx.CACHE / "reference_g0.pt", weights_only=False, map_location="cpu")
    gop = entry["gop"]
    assert tuple(gop.shape) == SHAPE_GOP
    with torch.inference_mode():
        c, ind = wrap(gop)
    assert tuple(c.shape) == (1, 1, 120, 8, 8), c.shape
    assert tuple(ind.shape) == (1, 4, 144, 4, 4), ind.shape
    print(f"[EXPORT] model built {time.perf_counter()-t0:.1f}s patch={patch_report}", flush=True)

    meta = dict(opset=None, status="pending", input_shape=list(SHAPE_GOP),
                output_common_shape=list(c.shape), output_individual_shape=list(ind.shape),
                patch=patch_report, tracing_input="real cache reference_g0 gop",
                dynamo=False, do_constant_folding=True)
    out = HERE / "encoder.onnx"
    for opset in (17, 18):
        try:
            t1 = time.perf_counter()
            torch.onnx.export(
                wrap, (gop,), str(out),
                input_names=["gop"], output_names=["common", "individual"],
                opset_version=opset, do_constant_folding=True, dynamo=False,
                dynamic_axes=None,
            )
            meta.update(opset=opset, status="ok",
                        export_seconds=round(time.perf_counter() - t1, 2),
                        onnx_bytes=out.stat().st_size)
            print(f"[EXPORT] ok opset={opset} bytes={meta['onnx_bytes']}", flush=True)
            break
        except TypeError as e:
            if "dynamo" in str(e):
                t1 = time.perf_counter()
                torch.onnx.export(
                    wrap, (gop,), str(out),
                    input_names=["gop"], output_names=["common", "individual"],
                    opset_version=opset, do_constant_folding=True,
                )
                meta.update(opset=opset, status="ok",
                            export_seconds=round(time.perf_counter() - t1, 2),
                            onnx_bytes=out.stat().st_size)
                print(f"[EXPORT] ok(no-dynamo) opset={opset}", flush=True)
                break
            meta.update(status="failed", error=str(e)[:500])
            raise
        except Exception as e:
            meta.update(status="failed", error=str(e)[:500])
            print(f"[EXPORT] opset={opset} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
    if meta["status"] != "ok":
        raise RuntimeError(f"encoder ONNX export failed: {meta.get('error')}")
    ctx.dump_json(HERE / "encoder_export_meta.json", meta)
    return model, meta


def precision_check(model, meta):
    """4 视频 ORT vs PyTorch：编码特征 max_abs_diff + 接 decoder.onnx 的重建 PSNR 偏差。"""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 8
    enc = ort.InferenceSession(str(HERE / "encoder.onnx"), so, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(ctx.DECODER_ONNX), so, providers=["CPUExecutionProvider"])
    assert [i.name for i in enc.get_inputs()] == ["gop"]

    results = {}
    for vname in ctx.VIDEOS:
        c_diff, i_diff, psnr_devs = [], [], []
        psnr_pt_list, psnr_ort_list = [], []
        gops = list(ctx.C.iter_gops(vname, N_PRECISION_GOP))
        for gop, actual in gops:
            with torch.inference_mode():
                cpt, ipt = ctx.codec.encode(model, gop)
            co, io = enc.run(None, {"gop": gop.detach().cpu().to(torch.float32).numpy()})
            co = torch.from_numpy(co); io = torch.from_numpy(io)
            c_diff.append((cpt - co).abs().max().item())
            i_diff.append((ipt - io).abs().max().item())
            # 接 decoder.onnx：两端都按同一量化 + 全 144 通道中性反量化口径解码。
            cq, icodes, _ = ctx.C.encode_frame(model, gop, BITS)
            icodes_o = ctx.C.quantize_experimental(io, BITS)[0]
            cq_o = ctx.C.quantize_experimental(co, BITS)[1]
            branch_pt = ctx.C.build_branch(icodes, list(range(144)), 144, BITS)
            branch_o = ctx.C.build_branch(icodes_o, list(range(144)), 144, BITS)
            out_pt = ctx.C.decode_to_frames(model, cq, branch_pt, actual)
            f_o = dec.run(None, {"common": cq_o.numpy(), "individual": branch_o.numpy()})[0]
            out_o = torch.from_numpy(np.ascontiguousarray(f_o))
            p_pt = float(np.mean([_psnr(out_pt[t], gop[0, t]) for t in range(actual)]))
            p_ort = float(np.mean([_psnr(out_o[0, t], gop[0, t]) for t in range(actual)]))
            psnr_pt_list.append(p_pt); psnr_ort_list.append(p_ort)
            psnr_devs.append(abs(p_pt - p_ort))
        results[vname] = dict(
            n_gop_checked=len(gops),
            common_max_abs_diff=max(c_diff),
            individual_max_abs_diff=max(i_diff),
            psnr_pytorch_mean=float(np.mean(psnr_pt_list)),
            psnr_ort_mean=float(np.mean(psnr_ort_list)),
            psnr_dev_db=max(psnr_devs),
            pass_feature=(max(c_diff) < 1e-5 and max(i_diff) < 1e-5),
            pass_psnr=(max(psnr_devs) < 1e-4),
        )
        r = results[vname]
        print(f"[PREC] {vname:11s} c_diff={r['common_max_abs_diff']:.3e} "
              f"i_diff={r['individual_max_abs_diff']:.3e} psnr_dev={r['psnr_dev_db']:.3e}dB "
              f"pass={r['pass_feature'] and r['pass_psnr']}", flush=True)

    summary = dict(
        all_pass=all(r["pass_feature"] and r["pass_psnr"] for r in results.values()),
        worst_common_max_abs_diff=max(r["common_max_abs_diff"] for r in results.values()),
        worst_individual_max_abs_diff=max(r["individual_max_abs_diff"] for r in results.values()),
        worst_psnr_dev_db=max(r["psnr_dev_db"] for r in results.values()),
        tol_psnr_db=1e-4, tol_feature=1e-5,
    )
    ctx.dump_json(HERE / "encoder_precision.json", dict(summary=summary, per_video=results))
    return summary, results


def main():
    t0 = time.perf_counter()
    model, meta = export()
    summary, results = precision_check(model, meta)
    print(f"[EXPORT+PREC] done in {time.perf_counter()-t0:.1f}s all_pass={summary['all_pass']}", flush=True)


if __name__ == "__main__":
    main()
