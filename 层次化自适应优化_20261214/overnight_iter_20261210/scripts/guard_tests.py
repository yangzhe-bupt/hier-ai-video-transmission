"""Phase 0 防回归护栏。任何分层/编解码代码改动前必须通过。

检查项：
  G0 权重 SHA256 == b77d15ca...
  G1 4 独立视频文件哈希互不相同；check.mp4 与 reference 同哈希（副本，禁入留出集）
  G2 METH-02 中性 0 口径：reference_original 4 GOP，A≈19.21dB / C≈21.28dB
  G3 METH-02 错误口径对照：填 -1 得到显著更低 PSNR（证明口径确实被校验）
  G4 逐帧 A<=B25<=B50<=C 单调、字节严格单调
  G5 模型推理确定性：同输入两次 encode 逐位一致（seed 非变异维度 METH-01）
输出 reports/guard_tests_report.json；失败 exit 1。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

NAMES = ["A_common_only", "B_ch25", "B_ch50", "C_full"]
FRACS = [0.0, 0.25, 0.50, 1.0]


def run():
    checks = {}

    # G0 权重
    ckpt_sha = C.sha256_file(C.CHECKPOINT)
    checks["G0_checkpoint_sha256"] = {
        "value": ckpt_sha, "expected": C.EXPECTED_CKPT_SHA,
        "pass": ckpt_sha == C.EXPECTED_CKPT_SHA,
    }

    # G1 视频哈希
    file_sha = {k: C.sha256_file(p) for k, p in C.VIDEOS.items()}
    pix_sha = {k: C.video_pixel_sha(k, count=2) for k in C.VIDEOS}
    dup_sha = C.sha256_file(C.FORBIDDEN_DUP)
    four_file = list(file_sha.values())
    checks["G1_four_videos_distinct"] = {
        "file_sha256": file_sha, "pixel_sha256": pix_sha,
        "all_files_distinct": len(set(four_file)) == 4,
        "all_pixels_distinct": len(set(pix_sha.values())) == 4,
        "check_is_reference_copy": dup_sha == file_sha["reference"],
        "pass": len(set(four_file)) == 4 and len(set(pix_sha.values())) == 4
                and dup_sha == file_sha["reference"],
    }

    torch.manual_seed(0)
    torch.set_num_threads(2)
    model = C.build_model()

    # G2/G3/G4 基线复现（reference, 4 GOP x 4 帧）
    # 两种排序都测：index（已知 SSIM 反例，记为伪影）与 energy-desc（当前最优基线口径）。
    per = {order: {n: {"psnr": [], "ssim": [], "bytes": []} for n in NAMES}
           for order in ("index", "energy_desc")}
    wrong_psnr = []
    n_gop = 0
    with torch.inference_mode():
        for gop, actual in C.iter_gops("reference", 4):
            cq, icodes, cbytes = C.encode_frame(model, gop)
            energy = icodes.float().square().mean(dim=(0, 1, 3, 4))
            orders = {
                "index": list(range(icodes.shape[2])),
                "energy_desc": torch.argsort(energy, descending=True).tolist(),
            }
            for order_name, order in orders.items():
                for name, frac in zip(NAMES, FRACS):
                    k = int(len(order) * frac)
                    branch = C.build_branch(icodes, order, k)
                    kept = order[:k]
                    ibytes = C.pack_bytes(icodes[:, :, kept, :, :]) if k > 0 else 0
                    frames = C.decode_to_frames(model, cq, branch, actual)
                    for t in range(actual):
                        per[order_name][name]["psnr"].append(C.psnr(frames[t], gop[0, t]))
                        per[order_name][name]["ssim"].append(C.ssim(frames[t], gop[0, t]))
                    per[order_name][name]["bytes"].append(cbytes + ibytes)
            # G3 错误口径：B50 填 -1（用 index 前 72 通道，与历史反例同构造）
            wrong_branch = C.build_branch_wrong(icodes, orders["index"], int(icodes.shape[2] * 0.5))
            wrong_frames = C.decode_to_frames(model, cq, wrong_branch, actual)
            for t in range(actual):
                wrong_psnr.append(C.psnr(wrong_frames[t], gop[0, t]))
            n_gop += 1

    # 基线锚定口径 = energy_desc（当前最优分层排序）；A/C 档与排序无关。
    summary = {}
    for n in NAMES:
        summary[n] = {
            "psnr_mean": round(float(np.mean(per["energy_desc"][n]["psnr"])), 4),
            "ssim_mean": round(float(np.mean(per["energy_desc"][n]["ssim"])), 5),
            "bytes": int(per["energy_desc"][n]["bytes"][0]),
            "frames": len(per["energy_desc"][n]["psnr"]),
        }
    # index 口径仅作已知伪影记录（11号文档已裁决），不参与护栏判定。
    index_ssim = [round(float(np.mean(per["index"][n]["ssim"])), 5) for n in NAMES]
    a_db, c_db = summary["A_common_only"]["psnr_mean"], summary["C_full"]["psnr_mean"]
    checks["G2_neutral_zero_baseline"] = {
        "gops": n_gop, "summary": summary,
        "A_expected_approx": 19.21, "C_expected_approx": 21.27978,
        "pass": abs(a_db - 19.21) < 0.25 and abs(c_db - 21.27978) < 0.25,
    }
    wrong_mean = float(np.mean(wrong_psnr))
    checks["G3_minus_one_counterexample"] = {
        "B50_wrong_fill_psnr_mean": round(wrong_mean, 4),
        "B50_correct_fill_psnr_mean": summary["B_ch50"]["psnr_mean"],
        "pass": wrong_mean < summary["B_ch50"]["psnr_mean"] - 1.0,
    }

    ps = [summary[n]["psnr_mean"] for n in NAMES]
    ss = [summary[n]["ssim_mean"] for n in NAMES]
    bs = [summary[n]["bytes"] for n in NAMES]
    checks["G4_monotonic"] = {
        "scope": "energy_desc (current best layering criterion)",
        "psnr_means": ps, "ssim_means": ss, "bytes": bs,
        "index_ssim_means_known_artifact": index_ssim,
        "index_ssim_drops_at_B25": index_ssim[0] > index_ssim[1],
        "note": "index 排序 B25 SSIM 下降是 11号文档已裁决的索引截断伪影；能量降序消除，故护栏以能量降序为准",
        "psnr_nonincreasing_violations": sum(1 for i in range(3) if ps[i] > ps[i + 1] + 1e-6),
        "ssim_nonincreasing_violations": sum(1 for i in range(3) if ss[i] > ss[i + 1] + 1e-9),
        "bytes_strict": all(bs[i] < bs[i + 1] for i in range(3)),
        "pass": all(ps[i] <= ps[i + 1] + 1e-6 for i in range(3))
                and all(ss[i] <= ss[i + 1] + 1e-9 for i in range(3))
                and all(bs[i] < bs[i + 1] for i in range(3)),
    }

    # G5 确定性（METH-01）
    gop0, _ = next(C.iter_gops("reference", 1))
    with torch.inference_mode():
        c1, i1, _ = C.encode_frame(model, gop0)
        torch.manual_seed(123)
        c2, i2, _ = C.encode_frame(model, gop0)
    det = torch.equal(c1, c2) and torch.equal(i1, i2)
    checks["G5_deterministic_inference"] = {
        "same_bits_after_seed_change": det, "pass": det,
    }

    all_pass = all(v["pass"] for v in checks.values())
    return {
        "phase": "Phase0", "evidence_kind": "guard_tests_baseline_freeze",
        "status": "PASS" if all_pass else "FAIL",
        "limits": ["offline_only", "3bit", "no LPIPS (package unavailable)",
                   "seed is NOT a variation dimension (METH-01)"],
        "checks": checks, "all_pass": all_pass,
    }


if __name__ == "__main__":
    report = run()
    C.dump_json(C.BASE / "reports/guard_tests_report.json", report)
    print(json.dumps({
        "all_pass": report["all_pass"],
        "G2_psnr": report["checks"]["G2_neutral_zero_baseline"]["summary"],
        "G3_wrong": report["checks"]["G3_minus_one_counterexample"],
        "G4": report["checks"]["G4_monotonic"],
        "G1_pixels": report["checks"]["G1_four_videos_distinct"]["pixel_sha256"],
    }, ensure_ascii=False, indent=2))
    sys.exit(0 if report["all_pass"] else 1)
