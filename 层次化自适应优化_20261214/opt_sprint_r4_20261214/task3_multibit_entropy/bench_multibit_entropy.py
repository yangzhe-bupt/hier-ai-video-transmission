# -*- coding: utf-8 -*-
"""任务3验证：4 视频×10 GOP 量化前浮点特征 -> 3/4/5/6bit 均匀量化 -> 无损压缩验证。

- 用 Model A 真实编码器输出（common [1,1,120,8,8] / individual [1,4,144,4,4]）；
- 均匀量化 step=2/(2^bits-1)，codes=round((clamp(-1,1)+1)/step)（3bit 与 packets.quantize 一致）；
- 强制断言 100% 比特无损；
- 统计原始/压缩字节、节省比例、等效码率 kbps@24fps、压缩+解压 ms/GOP；
- 3bit 对比：新算法 TemporalZigZag_U8_Zstd vs 第二轮 TemporalDelta_U8_Zstd。

注意：4/5/6bit 是提前适配，Model A 未在 >3bit 训练，不代表可交付画质。
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "overnight_iter_20261210" / "scripts"))
sys.path.insert(0, str(ROOT / "opt_sprint_r2_20261211" / "sub2_entropy_v2"))

import entropy_v3_multibit as V3
import best_entropy_v2 as E2
import common as C

BITS_LIST = (3, 4, 5, 6)
N_GOP = 10


def uniform_quant(x: torch.Tensor, bits: int) -> np.ndarray:
    level = (1 << bits) - 1
    step = 2.0 / level
    codes = torch.round((x.clamp(-1, 1) + 1) / step).clamp(0, level).to(torch.uint8)
    return codes.numpy()


def main():
    smoke = "--smoke" in sys.argv
    n = 2 if smoke else N_GOP
    assert V3.self_test(), "entropy_v3 self_test failed"
    torch.set_num_threads(8)
    model = C.build_model()
    rows = []
    per_video = {}
    for name in ("reference", "sample", "Johnny", "FourPeople"):
        gops = [(g, a) for g, a in C.iter_gops(name, count=n + 2) if a >= 4][:n]
        t_enc = time.perf_counter()
        feats = []
        for gop, _a in gops:
            common_t, individual_t = C.codec.encode(model, gop)
            feats.append((common_t, individual_t))
        enc_s = time.perf_counter() - t_enc
        per_video[name] = dict(gops=len(feats), encode_s=round(enc_s, 3))
        for bits in BITS_LIST:
            t0 = time.perf_counter()
            raw_bytes = 0
            comp_bytes = 0
            for common_t, individual_t in feats:
                cc = uniform_quant(common_t, bits)
                ci = uniform_quant(individual_t, bits)
                raw_bytes += cc.nbytes + ci.nbytes
                wc, cs, ix = V3.compress_codes(cc, ci, b"\x00" * 18, V3.DEFAULT_SCHEME, bits)
                comp_bytes += wc
                # 强制 100% 比特无损
                blob = V3.compress_gop(cc, ci, b"\x00" * 18, None, V3.DEFAULT_SCHEME, bits)
                dc, di, _dh = V3.decompress_gop(blob)
                assert np.array_equal(cc, dc), f"{name} bits={bits} common lossless FAIL"
                assert np.array_equal(ci, di), f"{name} bits={bits} individual lossless FAIL"
            dur = time.perf_counter() - t0
            savings = (1.0 - comp_bytes / raw_bytes) * 100.0 if raw_bytes else 0.0
            kbps = comp_bytes * 8 / (len(feats) * 4 / 24.0) / 1000.0
            rows.append(dict(video=name, bits=bits, gops=len(feats),
                             raw_bytes=raw_bytes, compressed_bytes=comp_bytes,
                             savings_pct=round(savings, 2), equivalent_kbps=round(kbps, 2),
                             compress_decompress_ms_per_gop=round(dur * 1000.0 / len(feats), 3),
                             bit_exact=True))
        print(f"[B3] {name} {len(feats)} GOP done", flush=True)

    # 3bit 新旧算法对比（同一批真实量化码）
    cmp_rows = []
    for name in ("reference", "sample", "Johnny", "FourPeople"):
        gops = [(g, a) for g, a in C.iter_gops(name, count=n + 2) if a >= 4][:n]
        for gop, _a in gops:
            common_t, individual_t = C.codec.encode(model, gop)
            cc = uniform_quant(common_t, 3)
            ci = uniform_quant(individual_t, 3)
            _w_new, cs_new, ix_new = V3.compress_codes(cc, ci, b"\x00" * 18, V3.DEFAULT_SCHEME, 3)
            _w_old, cs_old, ix_old = E2.compress_codes(cc, ci, b"\x00" * 18, "TemporalDelta_U8_Zstd")
            cmp_rows.append(dict(video=name,
                                 new_zigzag_bytes=len(cs_new) + len(ix_new) + 18,
                                 old_mod8_bytes=len(cs_old) + len(ix_old) + 18))

    def agg(key):
        return round(float(np.mean([r[key] for r in rows])), 3)

    by_bits = {}
    for bits in BITS_LIST:
        sub = [r for r in rows if r["bits"] == bits]
        by_bits[str(bits)] = dict(
            raw_bytes_mean=round(float(np.mean([r["raw_bytes"] for r in sub])), 1),
            compressed_bytes_mean=round(float(np.mean([r["compressed_bytes"] for r in sub])), 1),
            savings_pct_mean=round(float(np.mean([r["savings_pct"] for r in sub])), 2),
            equivalent_kbps_mean=round(float(np.mean([r["equivalent_kbps"] for r in sub])), 2),
            cd_ms_per_gop_mean=round(float(np.mean([r["compress_decompress_ms_per_gop"] for r in sub])), 3),
            all_bit_exact=all(r["bit_exact"] for r in sub),
        )
    new_mean = float(np.mean([r["new_zigzag_bytes"] for r in cmp_rows]))
    old_mean = float(np.mean([r["old_mod8_bytes"] for r in cmp_rows]))
    report = dict(
        created_at="2026-12-14", smoke=smoke, scheme_new=V3.DEFAULT_SCHEME,
        scheme_old="TemporalDelta_U8_Zstd", model="Model A (mst_trained.pt, b77d15ca)",
        quant="uniform step=2/(2^bits-1); 3bit equivalent to packets.quantize",
        videos=("reference", "sample", "Johnny", "FourPeople"), gops_per_video=n,
        bit_exact_all=all(r["bit_exact"] for r in rows),
        by_bits=by_bits, per_video=per_video, rows=rows,
        cmp_3bit=dict(new_zigzag_bytes_mean=round(new_mean, 1),
                      old_mod8_bytes_mean=round(old_mean, 1),
                      new_smaller=bool(new_mean < old_mean),
                      delta_bytes=round(new_mean - old_mean, 1)),
        note="4/5/6bit 为提前适配，Model A 未在这些位宽训练，不代表可交付画质；LPIPS=NA",
    )
    C.dump_json(HERE / "task3_multibit_report.json", report)
    print(f"[B3] DONE bit_exact={report['bit_exact_all']} "
          f"cmp3 new={round(new_mean,1)} old={round(old_mean,1)}", flush=True)


if __name__ == "__main__":
    main()
