"""临时探针：用已有 3-GOP 缓存测量 TemporalDelta_U8_Zstd 真实压缩尺寸（只读引用）。"""
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OVN = Path("E:/PING_6G_AI_Codec_20261209/overnight_iter_20261210/scripts")
E2 = Path("E:/PING_6G_AI_Codec_20261209/opt_sprint_r2_20261211/sub2_entropy_v2")
S3 = Path("E:/PING_6G_AI_Codec_20261209/opt_sprint_20261211/sub3_fec_adapt")
for p in (str(OVN), str(E2), str(S3)):
    if p not in sys.path:
        sys.path.insert(0, p)
import common as C
from phase1_layering import ensure_cache, channel_energy
import best_entropy_v2 as E
from adaptive.packets import pack

torch.set_num_threads(2)
model = C.build_model()
cache = ensure_cache(model)
SCHEME = "TemporalDelta_U8_Zstd"

for v in C.VIDEOS:
    e = cache[v][0]
    codes_c, _ = C.quantize_experimental(e["cq"][3], 3)
    cc = codes_c.numpy().astype(np.uint8)
    order = torch.argsort(channel_energy(e["icodes"][3]), descending=True).tolist()
    ic = e["icodes"][3].numpy()[:, :, order, :, :]
    # 压缩 common
    _, cs, _ = E.compress_codes(cc, np.zeros((1, 4, 0, 4, 4), np.uint8), b"", SCHEME)
    # 压缩 individual 各档
    sizes = {}
    for k in (30, 60, 90, 120, 144):
        _, _, ix = E.compress_codes(cc, ic[:, :, :k, :, :].copy(), b"", SCHEME)
        sizes[k] = len(ix)
    print(v, "Lc", len(cs), "Li", sizes, "raw_common", 2880, "raw_ind_144", 144*24)
