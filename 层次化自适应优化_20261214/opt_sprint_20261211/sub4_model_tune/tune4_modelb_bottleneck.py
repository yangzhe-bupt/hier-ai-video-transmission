"""S4-4 Model B（Common32 wide 6bit）瓶颈瘦身探索（CPU）。

冻结编码器主体，在 common+individual 拼接瓶颈 [B,4,64,32,32] 后接
1x1 Conv3d 降维（64→10）+ 空间 stride=2 + 4bit STE 量化 + ConvTranspose 还原；
名义特征码率 196608 B/GOP(6bit) → 5120 B/GOP(4bit)，约 0.98 Mbps@24fps。
留出 Johnny/FourPeople 与 Model A 21.28 dB 仅作跨模型参考，严禁混用口径。
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tune_common as T  # noqa: E402
import common as C  # noqa: E402

PAW = Path("E:/PING_6G_AI_Codec_20261209/_桌面主副本_PING班课程/PING_PAW_6BIT")


def quant4_ste(x):
    xq = (x.clamp(-1, 1) * 15).round() / 15
    return x + (xq - x).detach()


class SlimBottleneck(nn.Module):
    def __init__(self, channels=64, reduced=10, frames=4):
        super().__init__()
        self.down = nn.Conv3d(channels, reduced, kernel_size=1, stride=(1, 2, 2), bias=True)
        self.up = nn.ConvTranspose3d(reduced, channels, kernel_size=1, stride=(1, 2, 2),
                                 output_padding=(0, 1, 1), bias=True)
        nn.init.constant_(self.down.weight, 1.0 / channels)
        nn.init.constant_(self.down.bias, 0.0)
        nn.init.constant_(self.up.weight, 1.0 / reduced)
        nn.init.constant_(self.up.bias, 0.0)
        self.frames = frames

    def forward(self, cq, ind):
        x = torch.cat((cq, ind), dim=1).permute(0, 2, 1, 3, 4)
        z = self.down(x)
        z = quant4_ste(z)
        y = self.up(z).permute(0, 2, 1, 3, 4)
        return y.split((1, self.frames - 1), dim=1)


def load_model_b():
    sys.path.insert(0, str(PAW / "source/tools"))
    sys.path.insert(0, str(PAW / "source/step"))
    s1 = importlib.import_module("stage1_codec")
    codec = importlib.import_module("40_residual_full_codec")
    saved = torch.load(PAW / "assets/wide/best.pt", map_location="cpu", weights_only=False)
    model = s1.build_model(codec, "mstvsclike_common32_wide_detail")
    model.load_state_dict(saved["model"], strict=True)
    model.eval().requires_grad_(False)
    return model, saved


def encode_cache(model, cache):
    data = {}
    with torch.no_grad():
        for v in C.VIDEOS:
            for g in range(3):
                cq, ind, _ = model.encode_features(cache[v][g]["gop"])
                data[(v, g)] = (T.as_normal(cq), T.as_normal(ind))
    return data


def eval_b(model, bn, data, tag, videos=C.HOLDOUT, slim=True):
    res = {}
    with torch.no_grad():
        for v in videos:
            ps, ss = [], []
            for g in range(3):
                e = data[(v, g)]
                cq, ind = e
                if slim:
                    cq, ind = bn(cq, ind)
                out, _ = model.decode_features(cq, ind)
                ref = T.as_normal(cache_ref[v][g]["gop"])
                for t in range(ref.shape[1]):
                    ps.append(C.psnr(out[0, t], ref[0, t]))
                    ss.append(C.ssim(out[0, t], ref[0, t]))
            res[v] = dict(psnr=round(float(np.mean(ps)), 4), ssim=round(float(np.mean(ss)), 5))
    C.dump_json(HERE / f"tune4_eval_{tag}.json", dict(tag=tag, device="CPU", results=res))
    T.record("tune4_metrics.jsonl", dict(step=tag, results=res))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--decoder", action="store_true", help="联合微调 Model B 解码器尾部")
    ap.add_argument("--suffix", default="", help="产物后缀，避免覆盖前一次实验")
    a = ap.parse_args()
    sfx = a.suffix
    t_start = time.time()
    global cache_ref
    model_b, saved = load_model_b()
    _, cache_ref = T.setup(threads=8)
    data = encode_cache(model_b, cache_ref)
    print(f"[S4-4] Model B loaded: variant={saved['variant']} bits={saved['quantization_bits']} "
          f"baseline_psnr_recorded={saved['metrics']['psnr_db']:.3f} device=CPU smoke={a.smoke}", flush=True)
    bn = SlimBottleneck()
    T.freeze_all(model_b)
    if a.decoder:
        dec_n = T.unfreeze(model_b, ["decoder_context", "detail_decoder", "spatial_decoder"])
        print(f"[S4-4] joint decoder fine-tune params={dec_n:,}", flush=True)
    with torch.no_grad():
        cq0, ind0 = data[("Johnny", 0)]
        print("[S4-4] bottleneck shapes:", tuple(cq0.shape), tuple(ind0.shape),
              "slim=", tuple(bn.down(torch.cat((cq0, ind0), 1).permute(0, 2, 1, 3, 4)).shape), flush=True)

    baseline_b = eval_b(model_b, bn, data, f"baseline_modelb_6bit_unslim{sfx}", slim=False)
    baseline_slim = eval_b(model_b, bn, data, f"baseline_slim_4bit_untrained{sfx}", slim=True)
    print("[S4-4] unslim:", baseline_b, "slim-untrained:", baseline_slim, flush=True)

    if a.smoke:
        cq, ind = data[("reference", 0)]
        cq, ind = bn(T.as_normal(cq), T.as_normal(ind))
        out, _ = model_b.decode_features(cq, ind)
        ref = T.as_normal(cache_ref["reference"][0]["gop"])
        loss = (out - ref).abs().mean() + 0.5 * (1 - T.ssim_loss(out, ref).mean())
        loss.backward()
        print(f"[S4-4] SMOKE OK loss={loss.item():.5f} wall={time.time()-t_start:.1f}s", flush=True)
        return

    groups = [dict(params=bn.parameters(), lr=5e-4)]
    if a.decoder:
        groups.append(dict(params=[p for p in model_b.parameters() if p.requires_grad], lr=1e-4))
    opt = torch.optim.Adam(groups)
    rng = np.random.default_rng(20261214)
    log = dict(device="CPU", direction="modelb_bottleneck_slim_4bit",
               checkpoint_sha256="a390a67d9408555ebb73d37df810799b8cc2690b214549487ba75fab6ca0e1b4",
               max_steps=40 if a.decoder else 25, max_seconds=1500, loss="L1+0.5*(1-SSIM)",
               joint_decoder_finetune=bool(a.decoder),
               bottleneck="Conv3d 64->10 1x1 stride(1,2,2) + 4bit STE + ConvTranspose3d 10->64",
               nominal_bytes_per_gop_original=196608, nominal_bytes_per_gop_slim=5120,
               nominal_mbps_original_24fps=round(196608 * 8 * 24 / 1e6, 3),
               nominal_mbps_slim_24fps=round(5120 * 8 * 24 / 1e6, 3),
               note="Model B 10.111Mbps 为项目既有口径；此处名义码率按特征元素×bit 透明计算，勿与 Model A 混用",
               holdout=list(C.HOLDOUT), baseline_unslim=baseline_b,
               baseline_slim_untrained=baseline_slim, steps=[])
    pairs = [(v, g) for v in C.TRAINSET for g in range(3)]
    for step in range(1, log["max_steps"] + 1):
        if time.time() - t_start > log["max_seconds"]:
            log["stop_reason"] = "time_limit"; break
        v, g = pairs[rng.integers(len(pairs))]
        cq, ind = data[(v, g)]
        cq2, ind2 = bn(cq, ind)
        out, _ = model_b.decode_features(cq, ind) if False else model_b.decode_features(cq2, ind2)
        ref = T.as_normal(cache_ref[v][g]["gop"])
        l1 = (out - ref).abs().mean()
        ss = T.ssim_loss(out, ref).mean()
        loss = l1 + 0.5 * (1 - ss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step()
        row = dict(step=step, train=f"{v}_g{g}", loss=round(loss.item(), 6),
                   l1=round(l1.item(), 6), ssim=round(ss.item(), 6))
        log["steps"].append(row)
        if step % 5 == 0:
            ev = eval_b(model_b, bn, data, f"step{step}{sfx}")
            row["holdout"] = ev
            print(f"[S4-4] step={step} loss={loss.item():.5f} "
                  f"PSNR={ev['Johnny']['psnr']:.2f}/{ev['FourPeople']['psnr']:.2f}dB", flush=True)
    log["elapsed_s"] = round(time.time() - t_start, 1)
    log["final"] = eval_b(model_b, bn, data, f"final{sfx}")
    log["weights"] = f"tune4_bottleneck_4bit{sfx}.pt"
    torch.save(bn.state_dict(), HERE / log["weights"])
    if a.decoder:
        torch.save({k: v.detach().cpu() for k, v in model_b.state_dict().items()
                    if any(k.startswith(p) for p in ("decoder_context", "detail_decoder", "spatial_decoder"))},
                   HERE / f"tune4_modelb_decoder{sfx}.pt")
    log["model_a_reference_only"] = dict(C_dB=21.28, note="不同模型/码率，仅作跨模型参考，不混用口径")
    C.dump_json(HERE / f"tune4_summary{sfx}.json", log)
    print("[S4-4] done", log["elapsed_s"], "s", flush=True)


if __name__ == "__main__":
    main()
