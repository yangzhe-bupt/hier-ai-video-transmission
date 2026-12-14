"""S4-1 Nested Dropout + L1/SSIM 复合损失微调 Model A 解码器尾部（CPU 轻量）。

- 冻结编码器/上采样/temporal_decoder.decode_stage5；只微调 decode_stage4 + spatial_decoder。
- 每 step 随机截断长度 K∈{0,18,36,54,72,108,144}，缺失 individual 通道填中性 0。
- 固定索引顺序（无动态排序头）评测 Johnny/FourPeople 逐帧 PSNR/SSIM 单调性。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tune_common as T  # noqa: E402
import common as C  # noqa: E402

KS = T.K_LIST
TIERS = T.TIER_KS


def eval_all(model, cache, tag):
    res = T.eval_holdout(model, cache, ks=KS)
    rows = {}
    for v, r in res.items():
        rows[v] = {f"K{k}": r["tiers"][k] for k in KS}
        for tier, k in zip(T.TIER_NAMES, TIERS):
            rows[v][tier] = r["tiers"][k]
        rows[v]["frame_monotonic"] = r["frame_monotonic"]
        rows[v]["tier_names"] = dict(zip(T.TIER_NAMES, [f"K{k}" for k in TIERS]))
    entry = dict(tag=tag, device="CPU", results=rows)
    C.dump_json(HERE / f"tune1_eval_{tag}.json", entry)
    T.record("tune1_metrics.jsonl", dict(step=tag, results=rows))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t_start = time.time()
    model, cache = T.setup(threads=8)
    T.freeze_all(model)
    tuned_n = T.unfreeze(model, ["temporal_decoder.decode_stage4", "spatial_decoder"])
    print(f"[S4-1] trainable params={tuned_n:,}, device=CPU, torch={torch.__version__}, smoke={a.smoke}", flush=True)

    baseline = eval_all(model, cache, "baseline")
    print("[S4-1] baseline:", json.dumps({v: {k: baseline[v][k] for k in ("A","B25","B50","C")} for v in baseline}, ensure_ascii=False), flush=True)

    if a.smoke:
        e = cache["reference"][0]
        cq = T.as_normal(e["cq"][3])
        icodes = T.as_normal(e["icodes"][3])
        branch = C.build_branch(icodes, list(range(icodes.shape[2])), 36, 3)
        opt = torch.optim.Adam(T.trainable_params([model]), lr=1e-5)
        t0 = time.time()
        out = T.decode_frames(model, cq, branch, e["actual"])
        loss = (out - e["gop"]).abs().mean() + 0.5 * (1 - T.ssim_loss(out, e["gop"]).mean())
        loss.backward()
        opt.step()
        print(f"[S4-1] SMOKE OK loss={loss.item():.5f} step_wall={time.time()-t0:.2f}s", flush=True)
        return

    opt = torch.optim.Adam(T.trainable_params([model]), lr=1e-5)
    rng = np.random.default_rng(20261211)
    log = dict(device="CPU", direction="nested_dropout_finetune", max_steps=30,
               max_seconds=1200, k_list=KS, loss="L1+0.5*(1-SSIM)",
               train_videos=list(C.TRAINSET), holdout=list(C.HOLDOUT),
               baseline=baseline, steps=[], every=5)
    train_pairs = [(v, g) for v in C.TRAINSET for g in range(3)]
    for step in range(1, log["max_steps"] + 1):
        if time.time() - t_start > log["max_seconds"]:
            log["stop_reason"] = "time_limit"
            break
        v, g = train_pairs[rng.integers(len(train_pairs))]
        e = cache[v][g]
        k = int(KS[rng.integers(len(KS))])
        cq = T.as_normal(e["cq"][3])
        icodes = T.as_normal(e["icodes"][3])
        branch = C.build_branch(icodes, list(range(icodes.shape[2])), k, 3)
        opt.zero_grad(set_to_none=True)
        out = T.decode_frames(model, cq, branch, e["actual"])
        l1 = (out - e["gop"]).abs().mean()
        ss = T.ssim_loss(out, e["gop"]).mean()
        loss = l1 + 0.5 * (1 - ss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(T.trainable_params([model]), 1.0)
        opt.step()
        row = dict(step=step, k=k, train=f"{v}_g{g}", loss=round(loss.item(), 6),
                   l1=round(l1.item(), 6), ssim=round(ss.item(), 6))
        log["steps"].append(row)
        if step % 5 == 0:
            ev = eval_all(model, cache, f"step{step}")
            row["holdout"] = {v: {k: ev[v][k] for k in ("A", "B25", "B50", "C")} for v in ev}
            row["monotonic_violations"] = {v: ev[v]["frame_monotonic"] for v in ev}
            print(f"[S4-1] step={step} loss={loss.item():.5f} "
                  f"PSNR(K0)={ev['Johnny']['A']['psnr']:.3f}/{ev['FourPeople']['A']['psnr']:.3f} "
                  f"PSNR(K144)={ev['Johnny']['C']['psnr']:.3f}/{ev['FourPeople']['C']['psnr']:.3f} "
                  f"viol={row['monotonic_violations']}", flush=True)
    log["elapsed_s"] = round(time.time() - t_start, 1)
    log["final"] = eval_all(model, cache, "final")
    log["weights"] = "tune1_nested_dropout.pt"
    T.save_delta({"temporal_decoder.decode_stage4": model.temporal_decoder.decode_stage4,
                  "spatial_decoder": model.spatial_decoder}, HERE / "tune1_nested_dropout.pt")
    C.dump_json(HERE / "tune1_summary.json", log)
    print("[S4-1] done", log["elapsed_s"], "s", flush=True)


if __name__ == "__main__":
    main()
