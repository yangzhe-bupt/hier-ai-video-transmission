"""诊断 OpenVINO 精度损失来源：ONNX直编 vs IR / 精度配置 / 禁用融合。"""
from __future__ import annotations
import sys, torch, numpy as np
from pathlib import Path
import openvino as ov

HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"E:/PING_6G_AI_Codec_20261209/overnight_iter_20261210/scripts")
sys.path.insert(0, str(HERE))
import common as C  # noqa
from export_decoder_onnx import DecodeWrap  # noqa

e = torch.load(C.BASE / "data/cache/reference_g0.pt", weights_only=False)
cq = e["cq"][3]; ic = e["icodes"][3]; br = C.build_branch(ic, list(range(ic.shape[2])), ic.shape[2], 3)
m = C.build_model()
with torch.inference_mode():
    ref = DecodeWrap(m)(cq, br).numpy()

core = ov.Core()
onnx = str(HERE / "decoder.onnx")
irxml = str(HERE / "decoder_ir/decoder.xml")

configs = [
    ("onnx_direct_LATENCY", onnx, {"PERFORMANCE_HINT": "LATENCY"}),
    ("onnx_direct_fp32", onnx, {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"}),
    ("ir_fp32", irxml, {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"}),
    ("ir_no_fusion", irxml, {"PERFORMANCE_HINT": "LATENCY"}),
]
for name, model_src, cfg in configs:
    try:
        comp = core.compile_model(model_src, "CPU", cfg)
        out = comp({"common": cq.numpy(), "individual": br.numpy()})[comp.output(0)]
        print(f"[OV] {name:22s} mae={float(np.abs(out-ref).mean()):.9f} max={float(np.abs(out-ref).max()):.6f}", flush=True)
    except Exception as ex:
        print(f"[OV] {name:22s} FAILED {str(ex)[:100]}", flush=True)

# 关闭特定融合：通过 ov_model 转换后禁用
try:
    om = ov.convert_model(onnx)
    for node in om.get_ops():
        pass
    comp = core.compile_model(om, "CPU", {"PERFORMANCE_HINT": "LATENCY"})
    out = comp({"common": cq.numpy(), "individual": br.numpy()})[comp.output(0)]
    print(f"[OV] {'convert_direct':22s} mae={float(np.abs(out-ref).mean()):.9f} max={float(np.abs(out-ref).max()):.6f}", flush=True)
except Exception as ex:
    print("[OV] convert_direct FAILED", str(ex)[:100], flush=True)
