# -*- coding: utf-8 -*-
"""只重跑 B1 的 stage_breakdown 并回填 report.json（不重跑 5 分钟 sweep）。"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R2 = HERE.parent
S1 = R2.parent / "opt_sprint_20261211"
SCRIPTS = R2.parent / "overnight_iter_20261210" / "scripts"
for p in [str(SCRIPTS), str(S1 / "sub2_speed"), str(S1 / "sub3_fec_adapt"), str(S1 / "sub1_quant")]:
    if p not in sys.path:
        sys.path.insert(0, p)
import common as C  # noqa
import rs_fec as R  # noqa
from adaptive.packets import pack  # noqa
import onnxruntime as ort

BITS = 3
torch.set_num_threads(8)
e = torch.load(C.BASE / "data/cache/reference_g0.pt", weights_only=False, map_location="cpu")
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
so.intra_op_num_threads = 16
so.inter_op_num_threads = 2
so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
sess = ort.InferenceSession(str(S1 / "sub2_speed" / "decoder.onnx"), so,
                            providers=["CPUExecutionProvider"])
import zstandard as zstd
codes, _ = C.quantize_experimental(e["cq"][BITS], BITS)
common_bytes = pack(codes.numpy(), BITS)

# 1) entropy decompress (zstd6, 最优方案)
comp = zstd.ZstdCompressor(level=6).compress(common_bytes)
t = time.perf_counter()
for _ in range(50):
    zstd.ZstdDecompressor().decompress(comp)
t_ent = (time.perf_counter() - t) / 50 * 1000

# 2) rs recover（丢1片，4+2）
shards = list(R.split_data(common_bytes, 4))
parity = R.rs_encode(common_bytes, 2)
shares = {0: shards[0], 1: shards[1], 2: shards[2], 4: parity[4], 5: parity[5]}
t = time.perf_counter()
for _ in range(50):
    R.rs_decode(dict(shares), total=6)
t_rs = (time.perf_counter() - t) / 50 * 1000

# 3) tensor build（dequant + build_branch 全通道）
icodes = e["icodes"][BITS]
t = time.perf_counter()
for _ in range(50):
    C.build_branch(icodes, list(range(144)), 144, BITS)
t_tb = (time.perf_counter() - t) / 50 * 1000

# 4) decode（ORT intra16/inter2/SEQ）
branch = C.build_branch(icodes, list(range(144)), 144, BITS)
cq_np, br_np = e["cq"][BITS].numpy(), branch.numpy()
for _ in range(5):
    sess.run(None, {"common": cq_np, "individual": br_np})
t = time.perf_counter()
for _ in range(50):
    sess.run(None, {"common": cq_np, "individual": br_np})
t_dec = (time.perf_counter() - t) / 50 * 1000

bd = dict(entropy_decompress_ms=round(t_ent, 3),
          rs_recover_ms=round(t_rs, 3),
          tensor_build_ms=round(t_tb, 3),
          decode_ms_per_gop=round(t_dec, 3),
          decode_ms_per_frame=round(t_dec / 4, 3),
          sum_per_gop_ms=round(t_ent + t_rs + t_tb + t_dec, 3),
          note="单GOP粒度拆分；decode用B1最优配置intra16/inter2/SEQ；熵解压用zstd6最优方案",
          lpips="NA")

rp = HERE / "report.json"
r = json.loads(rp.read_text(encoding="utf-8"))
r["stage_breakdown"] = bd
rp.write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("BREAKDOWN", json.dumps(bd, ensure_ascii=False))
