# -*- coding: utf-8 -*-
"""轻量只读探测：确认 GOP 数量、模型/ONNX 签名、打包 API。不跑实验。"""
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OVN = ROOT / "overnight_iter_20261210"
S1 = ROOT / "opt_sprint_20261211"
S2 = ROOT / "opt_sprint_r2_20261211"
R3 = ROOT / "opt_sprint_r3_20261212"
SUB1 = R3 / "sub1_tight_budget"
SUB2 = R3 / "sub2_enc_and_longgop"
for p in [str(OVN / "scripts"), str(S1 / "sub2_speed"), str(S1 / "sub3_fec_adapt"),
          str(S1 / "sub1_quant"), str(S2 / "sub2_entropy_v2"), str(S2 / "sub1_adapt_v2"),
          str(SUB1), str(SUB2)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import common as C
from adaptive.packets import pack, unpack, quantize

print("[probe] torch", torch.__version__)
# 视频 GOP 数量
for name, cnt in [("FourPeople", 80), ("Johnny", 80)]:
    seq = [(g, a) for g, a in C.iter_gops(name, count=cnt)]
    ok = [a for _, a in seq if a >= 4]
    g0 = seq[0][0]
    print(f"[probe] {name}: total={len(seq)} full4={len(ok)} shape={tuple(g0.shape)} first_actual={seq[0][1]}")

# PyTorch 编码签名
torch.set_num_threads(8)
model = C.build_model()
g, a = next(C.iter_gops("FourPeople", 1))
common_t, individual_t = C.codec.encode(model, g)
print("[probe] torch encode common", tuple(common_t.shape), "individual", tuple(individual_t.shape))
cq, icodes, cb = C.encode_frame(model, g, 3)
print("[probe] encode_frame cq", tuple(cq.shape), "icodes", tuple(icodes.shape), "common bytes", cb)
out = C.codec.decode(model, (cq, C.build_branch(icodes, list(range(icodes.shape[2])), icodes.shape[2], 3)))
print("[probe] torch decode out", tuple(out.shape))

# pack/unpack 往返
cc, _ = quantize(common_t, 3)
b = pack(cc.numpy(), 3)
cc2 = unpack(b, 120 * 8 * 8, 3)
print("[probe] common pack bytes", len(b), "roundtrip", np.array_equal(cc.numpy().reshape(-1), cc2.reshape(-1)))

# ONNX 签名
import onnxruntime as ort
for tag, path in [("encoder", SUB2 / "encoder.onnx"), ("decoder", S1 / "sub2_speed" / "decoder.onnx")]:
    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    ins = [(i.name, [d if isinstance(d, int) else str(d) for d in i.shape]) for i in sess.get_inputs()]
    outs = [(o.name, [d if isinstance(d, int) else str(d) for d in o.shape]) for o in sess.get_outputs()]
    print(f"[probe] {tag} inputs={ins} outputs={outs}")

print("[probe] ALL OK")
