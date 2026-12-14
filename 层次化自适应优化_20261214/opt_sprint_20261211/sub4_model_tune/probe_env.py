"""子Agent4 只读探针：模型结构/基线指标/权重键，不写源目录。"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import torch

SCRIPTS = Path("E:/PING_6G_AI_Codec_20261209/overnight_iter_20261210/scripts")
sys.path.insert(0, str(SCRIPTS))
import common as C
from phase1_layering import ensure_cache

torch.set_num_threads(8)
t0 = time.time()
model = C.build_model()
cache = ensure_cache(model)
print("[probe] model A built, cache ready", round(time.time()-t0,1), flush=True)

# parameter counts by top module
for name in ["spatial_encoder", "temporal_encoder", "common_extractor", "individual_extractor",
             "individual_upsample", "temporal_decoder", "spatial_decoder"]:
    m = getattr(model, name)
    n = sum(p.numel() for p in m.parameters())
    print(f"[probe] {name}: {n:,} params", flush=True)
print("[probe] spatial_decoder children:", [(n, sum(p.numel() for p in m.parameters())) for n,m in model.spatial_decoder.named_children()], flush=True)
print("[probe] temporal_decoder children:", [(n, sum(p.numel() for p in m.parameters())) for n,m in model.temporal_decoder.named_children()], flush=True)

# baseline holdout with fixed-index truncation (K list)
K_LIST = [0, 36, 72, 144]
for v in C.HOLDOUT + C.TRAINSET:
    row = {}
    for k in K_LIST:
        ps, ss = [], []
        for g in range(3):
            e = cache[v][g]
            branch = C.build_branch(e["icodes"][3], list(range(144)), k, 3)
            with torch.inference_mode():
                out = C.decode_to_frames(model, e["cq"][3], branch, e["actual"])
            for t in range(e["actual"]):
                ref = e["gop"][0, t]
                ps.append(C.psnr(out[t], ref)); ss.append(C.ssim(out[t], ref))
        row[k] = (round(float(np.mean(ps)),4), round(float(np.mean(ss)),5))
    print(f"[probe] {v} fixed-index K=>PSNR/SSIM: {row}", flush=True)

# Model B structure
PAW = Path("E:/PING_6G_AI_Codec_20261209/_桌面主副本_PING班课程/PING_PAW_6BIT")
sys.path.insert(0, str(PAW / "source/tools"))
sys.path.insert(0, str(PAW / "source/step"))
import stage1_codec as S1
import importlib
codecB = importlib.import_module("40_residual_full_codec")
savedB = torch.load(PAW / "assets/wide/best.pt", map_location="cpu", weights_only=False)
print("[probe] B keys:", list(savedB.keys()), "variant", savedB.get("variant"), flush=True)
mb = S1.build_model(codecB, "mstvsclike_common32_wide_detail")
mb.load_state_dict(savedB["model"], strict=True)
mb.eval().requires_grad_(False)
nB = sum(p.numel() for p in mb.parameters())
print("[probe] B params:", f"{nB:,}", flush=True)

# read one GOP from holdout cache and Model B encode it (center crop already 256)
e = cache["Johnny"][0]
def hook(n):
    def f(m, i, o):
        if isinstance(o, torch.Tensor): print(f"[probe] B hook {n}: {tuple(o.shape)}", flush=True)
    return f
hooks = []
for n in ["to_latent", "detail_encoder", "common_quantizer", "individual_quantizer", "detail_quantizer"]:
    if hasattr(mb, n): hooks.append(getattr(mb, n).register_forward_hook(hook(n)))
with torch.inference_mode():
    t1 = time.perf_counter()
    cqb, ib, _ = mb.encode_features(e["gop"])
    outb, _ = mb.decode_features(cqb, ib)
    print("[probe] B decode ms/frame:", round((time.perf_counter()-t1)*1000/e["actual"],2), flush=True)
    print("[probe] B psnr:", round(C.psnr(outb, e["gop"]),3), flush=True)
for h in hooks: h.remove()
print("[probe] done", round(time.time()-t0,1), "s", flush=True)
