"""子Agent4 共用工具：CPU 轻量微调、留出集评估、证据日志。只读桌面目录。"""
from __future__ import annotations
import sys, time, math
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SCRIPTS = Path("E:/PING_6G_AI_Codec_20261209/overnight_iter_20261210/scripts")
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
from phase1_layering import ensure_cache  # noqa: E402
from ssim_utils import ssim_map  # noqa: E402

K_LIST = [0, 18, 36, 54, 72, 108, 144]
TIER_KS = [0, 36, 72, 144]
TIER_NAMES = ["A", "B25", "B50", "C"]
MASK_PATTERNS = [(0,), (1,), (2,), (3,), (0, 1), (1, 2), (2, 3), (0, 3), (0, 2), (1, 3)]


def setup(threads=8, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    return C.build_model(), ensure_cache(None)


def load_cache():
    return ensure_cache(None)


def as_normal(x):
    """缓存可能来自 inference_mode；训练前复制成普通张量，避免 autograd 报错。"""
    y = torch.empty_like(x)
    y.copy_(x)
    return y


def decode_frames(model, cq, branch, actual, spatial_decoder=None):
    sd = model.spatial_decoder if spatial_decoder is None else spatial_decoder
    temporal = model.temporal_decoder(cq + model.individual_upsample(branch))
    return sd(temporal.flatten(0, 1)).reshape(1, 4, 3, 256, 256)


def ssim_loss(out, ref):
    """逐帧可导 SSIM，输出 [B,T] 或推平均值。"""
    outs = []
    for t in range(out.shape[1]):
        outs.append(ssim_map(out[0, t], ref[0, t]).mean())
    return torch.stack(outs)


def ssim_value(out, ref):
    vals = []
    for t in range(out.shape[1]):
        vals.append(C.ssim(out[0, t], ref[0, t]))
    return vals


def masked_cq(cq, mask_slices):
    x = cq.clone()
    if mask_slices:
        for s in mask_slices:
            x[:, :, s * 30:(s + 1) * 30, :, :] = 0.0
    return x


def eval_cells(model, entries, k, spatial_decoder=None, mask_slices=None):
    ps, ss, times = [], [], []
    for e in entries:
        branch = C.build_branch(e["icodes"][3], list(range(e["icodes"][3].shape[2])), k, 3)
        cq = masked_cq(e["cq"][3], mask_slices)
        with torch.inference_mode():
            t0 = time.perf_counter()
            out = decode_frames(model, cq, branch, e["actual"], spatial_decoder)
            times.append((time.perf_counter() - t0) * 1000 / e["actual"])
            ps.extend(C.psnr(out[0, t], e["gop"][0, t]) for t in range(e["actual"]))
            ss.extend(C.ssim(out[0, t], e["gop"][0, t]) for t in range(e["actual"]))
    return dict(psnr=round(float(np.mean(ps)), 4), ssim=round(float(np.mean(ss)), 5),
                ms_per_frame=round(float(np.median(times)), 3))


def eval_holdout(model, cache, spatial_decoder=None, ks=TIER_KS, masks=None, videos=C.HOLDOUT):
    """按视频/GOP/帧对齐逐帧单调违例检查（按均值对齐，避免不同长度差异）。"""
    res = {}
    for v in videos:
        per_k = {}
        for k in ks:
            cells = []
            for g in range(3):
                e = cache[v][g]
                branch = C.build_branch(e["icodes"][3], list(range(e["icodes"][3].shape[2])), k, 3)
                cq = masked_cq(e["cq"][3], masks)
                with torch.inference_mode():
                    out = decode_frames(model, cq, branch, e["actual"], spatial_decoder)
                cells.append(dict(
                    psnr=[C.psnr(out[0, t], e["gop"][0, t]) for t in range(e["actual"])],
                    ssim=[C.ssim(out[0, t], e["gop"][0, t]) for t in range(e["actual"])],
                ))
            per_k[k] = cells
        agg = {}
        for k, cells in per_k.items():
            agg[k] = dict(
                psnr=round(float(np.mean([x for c in cells for x in c["psnr"]])), 4),
                ssim=round(float(np.mean([x for c in cells for x in c["ssim"]])), 5),
            )
        viol = dict(psnr=0, ssim=0, comparisons=0)
        for fi in range(3 * 4):
            for metric in ("psnr", "ssim"):
                seq = []
                for k in ks:
                    vals = []
                    for c in per_k[k]:
                        if fi < len(c[metric]):
                            vals.append(c[metric][fi])
                    seq.append(float(np.mean(vals)) if vals else float("nan"))
                for i in range(len(ks) - 1):
                    if math.isnan(seq[i]) or math.isnan(seq[i+1]):
                        continue
                    viol["comparisons"] += 1 if metric == "psnr" else 0
                    if seq[i] > seq[i+1] + (1e-6 if metric == "psnr" else 1e-9):
                        viol[metric] += 1
        res[v] = dict(tiers=agg, frame_monotonic=viol)
    return res


def freeze_all(model):
    for p in model.parameters():
        p.requires_grad_(False)


def unfreeze(model, prefixes):
    n = 0
    for name, p in model.named_parameters():
        if any(name.startswith(pref) for pref in prefixes):
            p.requires_grad_(True)
            n += p.numel()
    return n


def trainable_params(modules):
    ps = []
    for m in modules:
        ps.extend(p for p in m.parameters() if p.requires_grad)
    return ps


def time_callable(fn, n_warm=2, n_run=8):
    for _ in range(n_warm):
        fn()
    ts = []
    for _ in range(n_run):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts))


def save_delta(modules, path, prefix_map=None):
    """只保存微调过的模块权重，避免落盘全量重复基线。"""
    out = {}
    for name, module in modules.items():
        key_prefix = (prefix_map or {}).get(name, name)
        for k, v in module.state_dict().items():
            out[f"{key_prefix}.{k}"] = v.detach().cpu()
    torch.save(out, path)


def record(path, obj):
    C.append_jsonl(HERE / path, obj)
    print("[S4] record", path, flush=True)
