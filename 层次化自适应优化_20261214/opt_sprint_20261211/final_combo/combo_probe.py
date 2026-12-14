"""联合集成烟雾测试：验证 zlib 熵编码 + RS-UEP + ORT 解码链路无损、口径一致。

只写 final_combo/，桌面与归档副本只读。1 GOP 快速验证；全量在 combo_test.py。
"""
from __future__ import annotations

import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OVN = ROOT.parent / "overnight_iter_20261210"
for p in [str(OVN / "scripts"), str(ROOT / "sub2_speed"), str(ROOT / "sub3_fec_adapt"),
          str(ROOT / "sub1_quant")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import common as C  # noqa: E402
from phase1_layering import ensure_cache, channel_energy  # noqa: E402
from fast_decoder import FastDecoder  # noqa: E402
import rs_fec as R  # noqa: E402
import fec_pipeline as F  # noqa: E402
from adaptive.packets import pack, unpack  # noqa: E402

BITS = 3


def main():
    torch.manual_seed(0)
    torch.set_num_threads(8)
    model = C.build_model()
    cache = ensure_cache(model)
    fd = FastDecoder("ort", threads=8)
    out = dict(checkpoint_sha=C.sha256_file(C.CHECKPOINT), videos={})

    for vname in C.VIDEOS:
        entry = cache[vname][0]
        cq = entry["cq"][BITS]
        icodes = entry["icodes"][BITS]
        # 能量降序排序（sub1/sub3 共同口径）
        order = torch.argsort(channel_energy(icodes), descending=True).tolist()
        codes_c, _ = C.quantize_experimental(cq, BITS)
        common_bytes = pack(codes_c.numpy(), BITS)
        assert len(common_bytes) == 2880

        # --- zlib 压缩率（sub1 KEEP_ENTROPY_ONLY）---
        c_raw = zlib.compress(common_bytes, 6)
        # individual 全码流打包
        ic_flat = icodes.numpy().reshape(-1).astype(np.uint8)
        ind_raw = np.packbits(((ic_flat[:, None] >> np.arange(BITS - 1, -1, -1)) & 1).reshape(-1)).tobytes()
        i_raw = zlib.compress(ind_raw, 6)

        # --- RS 分片逐片压缩可行性（sub3 × sub1）---
        shards = list(R.split_data(common_bytes, 4))  # 4×720B
        shard_z = sum(len(zlib.compress(s, 6)) for s in shards)
        parity = R.rs_encode(common_bytes, 2)
        rs2 = shards + [parity[4], parity[5]]
        rs2_z = sum(len(zlib.compress(s, 6)) for s in rs2)

        # --- 链路无损：common 原始字节 <-> 解压 ---
        c_back = zlib.decompress(c_raw)
        assert c_back == common_bytes
        # RS 恢复：丢弃 2 片
        got = {i: shards[i] for i in (0, 1)}
        got[4], got[5] = parity[4], parity[5]
        rec = R.rs_decode(got, total=6)
        assert rec == common_bytes, "RS(4,6) 丢2片恢复失败"

        # --- ORT 解码 vs PyTorch 基线，逐帧 PSNR ---
        k = 144
        branch = C.build_branch(icodes, order, k, BITS)
        byt, p95 = fd.decode_ms(cq, branch, n_warm=3, n_run=6)
        out_pytorch = C.decode_to_frames(model, cq, branch, entry["actual"])
        out_ort = fd.decode(cq, branch)
        devs = []
        for t in range(entry["actual"]):
            a, b = out_pytorch[t], out_ort[0, t]
            m = (a - b).square().mean().item()
            devs.append(float("inf") if m <= 0 else -10 * np.log10(m))

        out["videos"][vname] = dict(
            common_bytes=len(common_bytes), common_zlib=len(c_raw), common_zlib_ratio=round(len(c_raw)/len(common_bytes), 4),
            ind_raw=len(ind_raw), ind_zlib=len(i_raw), ind_zlib_ratio=round(len(i_raw)/len(ind_raw), 4),
            rs4_shards_z=shard_z, rs6_with_m2_z=rs2_z,
            rs_recover_ok=(rec == common_bytes),
            ort_ms=byt, ort_p95=p95, frames=entry["actual"],
            psnr_vs_torch_min=float(np.nanmin(devs)) if np.isfinite(devs).all() else "inf_some",
            psnr_vs_torch_all=[round(d, 7) if np.isfinite(d) else "inf" for d in devs],
        )
        print(f"[PROBE] {vname}: common {len(common_bytes)}->{len(c_raw)} ({len(c_raw)/len(common_bytes):.3f}), "
              f"ORT {byt}ms p95 {p95}ms, RS-recover OK, dev={devs[0]:.2e}dB", flush=True)

    C.dump_json(HERE / "combo_probe.json", out)
    print("[PROBE] DONE", flush=True)


if __name__ == "__main__":
    main()
