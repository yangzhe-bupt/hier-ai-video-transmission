"""诊断 ONNX 导出精度：legacy/dynamo × opset17/18 × constant_folding 组合。"""
from __future__ import annotations

import sys, json, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = Path("E:/PING_6G_AI_Codec_20261209/overnight_iter_20261210/scripts")
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))
import common as C  # noqa
from export_decoder_onnx import DecodeWrap, SHAPE_C, SHAPE_I  # noqa
import onnxruntime as ort

torch.set_num_threads(8)
model = C.build_model()
wrap = DecodeWrap(model).eval()
e = torch.load(C.BASE / "data/cache/reference_g0.pt", weights_only=False)
cq = e["cq"][3]; ic = e["icodes"][3]
br = C.build_branch(ic, list(range(ic.shape[2])), ic.shape[2], 3)
with torch.inference_mode():
    ref = wrap(cq, br).numpy()

c = torch.zeros(SHAPE_C); ind = torch.zeros(SHAPE_I)
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL; so.intra_op_num_threads = 4

configs = [
    ("legacy_o17_cf", dict(opset_version=17, do_constant_folding=True, dynamo=False)),
    ("legacy_o18_cf", dict(opset_version=18, do_constant_folding=True, dynamo=False)),
    ("legacy_o17_nocf", dict(opset_version=17, do_constant_folding=False, dynamo=False)),
    ("legacy_o18_nocf", dict(opset_version=18, do_constant_folding=False, dynamo=False)),
    ("dynamo_o18", dict(opset_version=18, dynamo=True)),
]
report = {}
for name, kw in configs:
    p = HERE / f"_diag_{name}.onnx"
    try:
        t = time.perf_counter()
        torch.onnx.export(wrap, (c, ind), str(p),
                          input_names=["common", "individual"], output_names=["frames"],
                          **kw)
        s = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
        out = s.run(None, {"common": cq.numpy(), "individual": br.numpy()})[0]
        mae = float(np.abs(out - ref).mean())
        mx = float(np.abs(out - ref).max())
        report[name] = dict(status="ok", mae=mae, max_abs=mx,
                            psnr_vs_torch=round(C.psnr(torch.from_numpy(out), torch.from_numpy(ref)), 4),
                            bytes=p.stat().st_size, sec=round(time.perf_counter()-t, 1))
        print(f"[DIAG] {name}: mae={mae:.8f} max={mx:.6f} psnr={report[name]['psnr_vs_torch']}dB", flush=True)
    except Exception as ex:
        report[name] = dict(status="failed", error=str(ex)[:300])
        print(f"[DIAG] {name}: FAILED {type(ex).__name__} {str(ex)[:120]}", flush=True)

(HERE / "diag_export.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
