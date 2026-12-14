"""逐级定位 ONNX 误差：导出暴露中间张量的模型，对比每级 PyTorch vs ORT。"""
from __future__ import annotations
import sys, torch, numpy as np
from pathlib import Path
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
sys.path.insert(0, r"E:/PING_6G_AI_Codec_20261209/overnight_iter_20261210/scripts")
sys.path.insert(0, str(HERE))
import common as C  # noqa
from onnx_patch import patch_relative_position_bias  # noqa

class StagesWrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, common, individual):
        ind_up = self.m.individual_upsample(individual)
        combined = common + ind_up
        temporal = self.m.temporal_decoder(combined)
        flat = temporal.flatten(0, 1)
        frames = self.m.spatial_decoder(flat).reshape(1, 4, 3, 256, 256)
        return ind_up, combined, temporal, flat, frames

torch.set_num_threads(8)
m = C.build_model(); patch_relative_position_bias()
w = StagesWrap(m).eval()
e = torch.load(C.BASE / "data/cache/reference_g0.pt", weights_only=False)
cq = e["cq"][3]; ic = e["icodes"][3]; br = C.build_branch(ic, list(range(ic.shape[2])), ic.shape[2], 3)
with torch.inference_mode():
    p = w(cq, br)
p = [x.numpy() for x in p]

pth = HERE / "_stages.onnx"
c = torch.zeros(1,1,120,8,8); ind = torch.zeros(1,4,144,4,4)
torch.onnx.export(w, (c, ind), str(pth),
                  input_names=["common","individual"],
                  output_names=["ind_up","combined","temporal","flat","frames"],
                  opset_version=17, do_constant_folding=True, dynamo=False)

so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL; so.intra_op_num_threads=4
s = ort.InferenceSession(str(pth), so, providers=["CPUExecutionProvider"])
o = s.run(None, {"common": cq.numpy(), "individual": br.numpy()})
for name, a, b in zip(["ind_up","combined","temporal","flat","frames"], o, p):
    print(f"[STAGE] {name:10s} shape={a.shape} mae={float(np.abs(a-b).mean()):.8f} max={float(np.abs(a-b).max()):.6f}", flush=True)
