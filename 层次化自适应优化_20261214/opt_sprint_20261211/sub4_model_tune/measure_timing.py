"""统一测量四个方向微调前后的留出集单帧解码耗时（CPU, 8 threads）。"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tune_common as T  # noqa: E402
import common as C  # noqa: E402
import tune3_lite_decoder as M3  # noqa: E402
import tune4_modelb_bottleneck as M4  # noqa: E402

torch.set_num_threads(8)
base, cache = T.setup(threads=8)
e = cache["Johnny"][0]
out = dict(device="CPU", threads=8, video="Johnny", gop=0)


def time_a(model, spatial=None, k=0):
    cq = e["cq"][3]
    branch = C.build_branch(e["icodes"][3], list(range(144)), k, 3)
    with torch.no_grad():
        return round(T.time_callable(lambda: T.decode_frames(model, cq, branch, e["actual"], spatial),
                                     n_warm=4, n_run=10) / e["actual"], 3)


for k in (0, 144):
    out[f"modelA_base_K{k}_ms"] = time_a(base, k=k)
    for tag, pt in (("tune1", "tune1_nested_dropout.pt"), ("tune2", "tune2_packet_mask.pt")):
        m = C.build_model()
        m.load_state_dict(torch.load(HERE / pt, map_location="cpu"), strict=False)
        out[f"{tag}_K{k}_ms"] = time_a(m, k=k)
    student = M3.LiteSpatialDecoder(base.spatial_decoder)
    student.load_state_dict(torch.load(HERE / "tune3_lite_spatial_decoder.pt", map_location="cpu"), strict=False)
    out[f"tune3_student_full_K{k}_ms"] = time_a(base, student, k)

mb, _ = M4.load_model_b()
data = M4.encode_cache(mb, cache)
cq, ind = data[("Johnny", 0)]


def time_b(bn=None):
    with torch.no_grad():
        def fn():
            c, i = (bn(cq, ind) if bn else (cq, ind))
            mb.decode_features(c, i)
        return round(T.time_callable(fn, n_warm=2, n_run=5) / 4, 3)


out["modelB_unslim_ms"] = time_b()
for tag, pt in (("tune4_bn_only", "tune4_bottleneck_4bit.pt"),
                ("tune4_bn_decoder", "tune4_bottleneck_4bit_dec.pt")):
    p = HERE / pt
    if p.exists():
        bn = M4.SlimBottleneck()
        bn.load_state_dict(torch.load(p, map_location="cpu"), strict=True)
        out[f"{tag}_ms"] = time_b(bn)
C.dump_json(HERE / "timing_summary.json", out)
print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
