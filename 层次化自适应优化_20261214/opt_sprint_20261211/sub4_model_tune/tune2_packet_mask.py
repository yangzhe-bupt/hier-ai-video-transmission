"""S4-2 包级丢包 Mask 联合微调（借鉴 GRACE 思路，CPU 轻量）。

common 张量 [1,1,120,8,8] 按通道分 4 片（每片 30 通道），随机置零 1–2 片；
全程无 FEC、无重传，individual 保留全部 144 通道，缺失 common 一律填中性 0。
留出集 Johnny/FourPeople 上固定 10 种 mask 评测（4 单片 + 6 双片）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tune_common as T  # noqa: E402
import common as C  # noqa: E402


def eval_masks(model, cache, tag):
    out = {}
    for v in C.HOLDOUT:
        patterns = {}
        for m in T.MASK_PATTERNS:
            record = {}
            for k in (144, 0):
                cells = []
                for g in range(3):
                    e = cache[v][g]
                    cq = T.masked_cq(T.as_normal(e["cq"][3]), m)
                    branch = C.build_branch(T.as_normal(e["icodes"][3]),
                                            list(range(e["icodes"][3].shape[2])), k, 3)
                    with torch.inference_mode():
                        rec = T.decode_frames(model, cq, branch, e["actual"])
                    cells.append(dict(
                        psnr=[C.psnr(rec[0, t], e["gop"][0, t]) for t in range(e["actual"])],
                        ssim=[C.ssim(rec[0, t], e["gop"][0, t]) for t in range(e["actual"])],
                    ))
                record[f"K{k}"] = dict(
                    psnr=round(float(np.mean([x for c in cells for x in c["psnr"]])), 4),
                    ssim=round(float(np.mean([x for c in cells for x in c["ssim"]])), 5))
            patterns[str(m)] = record
        out[v] = dict(patterns=patterns,
                      mean_psnr_K144=round(float(np.mean([p["K144"]["psnr"] for p in patterns.values()])), 4),
                      mean_ssim_K144=round(float(np.mean([p["K144"]["ssim"] for p in patterns.values()])), 5),
                      mean_psnr_K0=round(float(np.mean([p["K0"]["psnr"] for p in patterns.values()])), 4),
                      mean_ssim_K0=round(float(np.mean([p["K0"]["ssim"] for p in patterns.values()])), 5))
    entry = dict(tag=tag, device="CPU", direction="common_burst_mask", masks=T.MASK_PATTERNS,
                 note="直接丢基础层分片，无 FEC/重传；PSNR 仅表征可解码性，不称画质提升", results=out)
    C.dump_json(HERE / f"tune2_eval_{tag}.json", entry)
    T.record("tune2_metrics.jsonl", dict(step=tag, results=out))
    return out


def eval_clean(model, cache, tag):
    res = T.eval_holdout(model, cache, ks=T.TIER_KS)
    out = {v: {tier: res[v]["tiers"][k] for tier, k in zip(T.TIER_NAMES, T.TIER_KS)}
           for v in res}
    C.dump_json(HERE / f"tune2_clean_{tag}.json", dict(tag=tag, results=out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t_start = time.time()
    model, cache = T.setup(threads=8)
    T.freeze_all(model)
    tuned_n = T.unfreeze(model, ["temporal_decoder.decode_stage4", "spatial_decoder"])
    print(f"[S4-2] trainable={tuned_n:,} device=CPU smoke={a.smoke}", flush=True)
    baseline = eval_masks(model, cache, "baseline")
    clean0 = eval_clean(model, cache, "baseline")
    print("[S4-2] baseline mask mean:", {v: (baseline[v]["mean_psnr_K144"], baseline[v]["mean_psnr_K0"]) for v in baseline}, flush=True)

    if a.smoke:
        e = cache["reference"][0]
        cq = T.masked_cq(T.as_normal(e["cq"][3]), (0, 2))
        branch = C.build_branch(T.as_normal(e["icodes"][3]), list(range(144)), 144, 3)
        opt = torch.optim.Adam(T.trainable_params([model]), lr=1e-5)
        out = T.decode_frames(model, cq, branch, e["actual"])
        loss = (out - e["gop"]).abs().mean() + 0.5 * (1 - T.ssim_loss(out, e["gop"]).mean())
        loss.backward(); opt.step()
        print(f"[S4-2] SMOKE OK loss={loss.item():.5f} wall={time.time()-t_start:.1f}s", flush=True)
        return

    opt = torch.optim.Adam(T.trainable_params([model]), lr=1e-5)
    rng = np.random.default_rng(20261212)
    log = dict(device="CPU", direction="packet_mask_joint_finetune", device_detail="torch 2.15.0+cpu",
               max_steps=30, max_seconds=1200, loss="L1+0.5*(1-SSIM)", common_slices=4,
               slices_per_step=[1, 2], mask_patterns=T.MASK_PATTERNS,
               train_videos=list(C.TRAINSET), holdout=list(C.HOLDOUT),
               baseline=baseline, baseline_clean=clean0, steps=[])
    pairs = [(v, g) for v in C.TRAINSET for g in range(3)]
    for step in range(1, log["max_steps"] + 1):
        if time.time() - t_start > log["max_seconds"]:
            log["stop_reason"] = "time_limit"; break
        v, g = pairs[rng.integers(len(pairs))]
        e = cache[v][g]
        n_mask = int(rng.integers(1, 3))
        m = tuple(int(x) for x in rng.choice(4, size=n_mask, replace=False))
        cq = T.masked_cq(T.as_normal(e["cq"][3]), m)
        k = int(rng.choice([0, 36, 144]))
        branch = C.build_branch(T.as_normal(e["icodes"][3]), list(range(144)), k, 3)
        opt.zero_grad(set_to_none=True)
        out = T.decode_frames(model, cq, branch, e["actual"])
        l1 = (out - e["gop"]).abs().mean()
        ss = T.ssim_loss(out, e["gop"]).mean()
        loss = l1 + 0.5 * (1 - ss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(T.trainable_params([model]), 1.0)
        opt.step()
        row = dict(step=step, mask=list(m), k=k, train=f"{v}_g{g}", loss=round(loss.item(), 6),
                   l1=round(l1.item(), 6), ssim=round(ss.item(), 6))
        log["steps"].append(row)
        if step % 5 == 0:
            ev = eval_masks(model, cache, f"step{step}")
            clean = eval_clean(model, cache, f"step{step}")
            row["holdout_mask_mean"] = {v: [ev[v]["mean_psnr_K144"], ev[v]["mean_psnr_K0"]] for v in ev}
            print(f"[S4-2] step={step} loss={loss.item():.5f} "
                  f"mask_psnr={row['holdout_mask_mean']} "
                  f"clean_A={clean['Johnny']['A']['psnr']}/{clean['FourPeople']['A']['psnr']}",
                  flush=True)
    log["elapsed_s"] = round(time.time() - t_start, 1)
    log["final"] = eval_masks(model, cache, "final")
    log["final_clean"] = eval_clean(model, cache, "final")
    log["weights"] = "tune2_packet_mask.pt"
    T.save_delta({"temporal_decoder.decode_stage4": model.temporal_decoder.decode_stage4,
                  "spatial_decoder": model.spatial_decoder}, HERE / "tune2_packet_mask.pt")
    C.dump_json(HERE / "tune2_summary.json", log)
    print("[S4-2] done", log["elapsed_s"], "s", flush=True)


if __name__ == "__main__":
    main()
