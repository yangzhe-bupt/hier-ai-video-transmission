"""S4-3 轻量 spatial_decoder 蒸馏（CPU）：3x3→Depthwise Separable、PixelShuffle、通道缩减。

- 学生：72→36→24→12 通道，SwinBlockPair 换 DW-PW 残差卷积，PatchExpansion 换 1x1 Conv + PixelShuffle。
- 蒸馏目标：教师 stage3/stage2/stage1 特征（按初始化选择的通道对齐）+ 教师重建图 + GT。
- 评测：教师/学生空间解码器单帧耗时 + 完整解码留出集 PSNR/SSIM。
"""
from __future__ import annotations

import argparse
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

C3, C2, C1 = 36, 24, 12


class DWSEBlock(nn.Module):
    """Depthwise Separable Conv 残差块，替换原 3x3 密集卷积/Swin 块。"""

    def __init__(self, ch):
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=ch, bias=False)
        self.pw1 = nn.Conv2d(ch, max(4, ch // 2), kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(max(4, ch // 2), ch, kernel_size=1, bias=True)
        nn.init.zeros_(self.pw2.weight)
        nn.init.zeros_(self.pw2.bias)

    def forward(self, x):
        return x + self.pw2(self.act(self.pw1(self.dw(x))))


class LiteSpatialDecoder(nn.Module):
    def __init__(self, teacher):
        super().__init__()
        self.stem = nn.Conv2d(72, C3, kernel_size=1, bias=False)
        self.stage3 = DWSEBlock(C3)
        self.expand3 = nn.Conv2d(C3, 4 * C2, kernel_size=1, bias=False)
        self.shuffle3 = nn.PixelShuffle(2)
        self.stage2 = DWSEBlock(C2)
        self.expand2 = nn.Conv2d(C2, 4 * C1, kernel_size=1, bias=False)
        self.shuffle2 = nn.PixelShuffle(2)
        self.stage1 = DWSEBlock(C1)
        self.expand1 = nn.Conv2d(C1, 12, kernel_size=1, bias=False)
        self.shuffle1 = nn.PixelShuffle(2)
        self.output_activation = nn.Sigmoid()
        self.sel_in, self.sel2, self.sel1 = self._init_from_teacher(teacher)

    def _init_from_teacher(self, teacher):
        def chan_norm(w):
            return w.reshape(w.shape[0], -1).abs().sum(1)
        w3 = teacher.expand3.expansion.weight.detach()
        w2 = teacher.expand2.expansion.weight.detach()
        w1 = teacher.expand1.expansion.weight.detach()
        # 输入通道按教师最深层 expansion 的列范数挑选。
        sel_in = torch.topk(w3.abs().sum(0), C3).indices.sort().values
        # 每层输出通道按教师 4*C 行范数分组挑选。
        def pick(w, n):
            g = chan_norm(w).reshape(-1, 4).sum(1)
            return torch.topk(g, n).indices.sort().values
        sel2 = pick(w2, C2)
        # w1 输出仅 3 个 RGB 通道（12=4*3 行），故按列范数选教师 stage1 的 12 个输入通道。
        sel1 = torch.topk(w1.abs().sum(0), C1).indices.sort().values
        with torch.no_grad():
            self.stem.weight.zero_()
            for i, c in enumerate(sel_in):
                self.stem.weight[i, c, 0, 0] = 1.0
            # 教师 Linear 行序 [Cout*4, Cin]，与 Conv2d+PixelShuffle 一致。
            def copy_expand(dst, teacher_w, sel_out, sel_src):
                rows = torch.cat([torch.arange(c * 4, c * 4 + 4) for c in sel_out.tolist()])
                dst.weight.copy_(teacher_w[rows][:, sel_src].unsqueeze(-1).unsqueeze(-1))
            copy_expand(self.expand3, w3, sel2, sel_in)
            copy_expand(self.expand2, w2, sel1, sel2)
            copy_expand(self.expand1, w1, torch.arange(3), sel1)
        return sel_in, sel2, sel1

    def forward(self, features, return_features=False):
        x = self.stem(features)
        f3 = self.stage3(x)
        x = self.shuffle3(self.expand3(f3))
        f2 = self.stage2(x)
        x = self.shuffle2(self.expand2(f2))
        f1 = self.stage1(x)
        x = self.shuffle1(self.expand1(f1))
        out = self.output_activation(x).unsqueeze(0)  # [1,4,3,256,256]，与项目解码口径一致
        if return_features:
            return out, [f3, f2, f1]
        return out


def _ridge_conv_weight(xs, ys, lam=1e-2):
    """最小二乘解 y≈W x，返回 Conv2d 权重 [out,in,1,1]。"""
    x = torch.cat([a.reshape(-1, a.shape[1]).float() for a in xs], dim=0)
    y = torch.cat([b.reshape(-1, b.shape[1]).float() for b in ys], dim=0)
    w = torch.linalg.solve(x.T @ x + lam * torch.eye(x.shape[1]), x.T @ y)
    return w.T.unsqueeze(-1).unsqueeze(-1)


def init_student_weights(student, model, cache):
    """逐层线性蒸馏初始化：后一层用前一层学生的真实输出做回归输入，避免误差累积。"""
    samples = []
    with torch.no_grad():
        for v in C.TRAINSET:
            for g in range(2):
                e = cache[v][g]
                cq = T.as_normal(e["cq"][3])
                branch = C.build_branch(T.as_normal(e["icodes"][3]), list(range(144)), 144, 3)
                feat, rec, tf = teacher_features(model, cq, branch, e["actual"])
                samples.append((feat, rec, tf))
        xs3 = [f[:, student.sel_in] for f, _, _ in samples]
        ys3 = [F.pixel_unshuffle(tf[1][:, student.sel2], 2) for _, _, tf in samples]
        student.expand3.weight.copy_(_ridge_conv_weight(xs3, ys3))

        xs2, ys2 = [], []
        for f, _, tf in samples:
            x3 = student.shuffle3(student.expand3(student.stage3(f[:, student.sel_in])))
            xs2.append(x3)
            ys2.append(F.pixel_unshuffle(tf[2][:, student.sel1], 2))
        student.expand2.weight.copy_(_ridge_conv_weight(xs2, ys2))

        xs1, ys1 = [], []
        for f, rec, tf in samples:
            x3 = student.shuffle3(student.expand3(student.stage3(f[:, student.sel_in])))
            x2 = student.shuffle2(student.expand2(student.stage2(x3)))
            xs1.append(x2)
            ys1.append(F.pixel_unshuffle(rec[0], 2))
        student.expand1.weight.copy_(_ridge_conv_weight(xs1, ys1))


def teacher_features(model, cq, branch, actual):
    temporal = model.temporal_decoder(cq + model.individual_upsample(branch))
    feat = temporal.flatten(0, 1).detach()
    hooks, feats = [], {}
    for name in ("stage3", "stage2", "stage1"):
        mod = getattr(model.spatial_decoder, name)
        def hook(m, inp, out, key=name):
            feats[key] = out.detach()
        hooks.append(mod.register_forward_hook(hook))
    with torch.no_grad():
        rec = model.spatial_decoder(feat)
    for h in hooks:
        h.remove()
    return feat, rec.detach().unsqueeze(0), [feats["stage3"], feats["stage2"], feats["stage1"]]


def eval_student(model, student, cache, tag):
    res = T.eval_holdout(model, cache, spatial_decoder=student, ks=T.TIER_KS)
    out = {v: {tier: res[v]["tiers"][k] for tier, k in zip(T.TIER_NAMES, T.TIER_KS)} for v in res}
    C.dump_json(HERE / f"tune3_eval_{tag}.json", dict(tag=tag, device="CPU", results=out))
    T.record("tune3_metrics.jsonl", dict(step=tag, results=out))
    return out


def measure_speed(model, student, cache):
    e = cache["Johnny"][0]
    cq = e["cq"][3]
    branch = C.build_branch(e["icodes"][3], list(range(144)), 144, 3)
    with torch.no_grad():
        temporal = model.temporal_decoder(cq + model.individual_upsample(branch))
        feat = temporal.flatten(0, 1)
    return dict(
        teacher_spatial_ms_per_frame=round(T.time_callable(lambda: model.spatial_decoder(feat)) / 4, 3),
        student_spatial_ms_per_frame=round(T.time_callable(lambda: student(feat)) / 4, 3),
        teacher_full_ms_per_frame=round(T.time_callable(lambda: T.decode_frames(model, cq, branch, e["actual"])) / 4, 3),
        student_full_ms_per_frame=round(T.time_callable(lambda: T.decode_frames(model, cq, branch, e["actual"], student)) / 4, 3),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t_start = time.time()
    model, cache = T.setup(threads=8)
    T.freeze_all(model)
    student = LiteSpatialDecoder(model.spatial_decoder)
    print(f"[S4-3] student params={sum(p.numel() for p in student.parameters()):,} "
          f"teacher spatial={sum(p.numel() for p in model.spatial_decoder.parameters()):,} "
          f"device=CPU smoke={a.smoke}", flush=True)
    # 采用教师 expansion 权重直传初始化（逐层岭回归初始化实测更差，保留函数作证据）。
    base_eval = eval_student(model, student, cache, "student_before")
    speed = measure_speed(model, student, cache)
    print("[S4-3] speed:", speed, flush=True)
    C.dump_json(HERE / "tune3_speed.json", dict(device="CPU", threads=8, speed=speed))
    if a.smoke:
        e = cache["reference"][0]
        cq, branch = T.as_normal(e["cq"][3]), C.build_branch(T.as_normal(e["icodes"][3]), list(range(144)), 36, 3)
        feat, rec, tf = teacher_features(model, cq, branch, e["actual"])
        out, sf = student(feat, return_features=True)
        loss = (out - e["gop"]).abs().mean() + 0.5 * (1 - T.ssim_loss(out, e["gop"]).mean()) + 0.5 * (out - rec).square().mean()
        loss.backward()
        print(f"[S4-3] SMOKE OK loss={loss.item():.5f} wall={time.time()-t_start:.1f}s", flush=True)
        return

    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    rng = np.random.default_rng(20261213)
    log = dict(device="CPU", direction="lite_spatial_decoder_distill", max_steps=200,
               max_seconds=1500, teacher="model_a_spatial_decoder", train_videos=list(C.TRAINSET),
               holdout=list(C.HOLDOUT), speed_before=speed, eval_before=base_eval, steps=[])
    pairs = [(v, g) for v in C.TRAINSET for g in range(3)]
    for step in range(1, log["max_steps"] + 1):
        if time.time() - t_start > log["max_seconds"]:
            log["stop_reason"] = "time_limit"; break
        v, g = pairs[rng.integers(len(pairs))]
        e = cache[v][g]
        k = int(T.TIER_KS[rng.integers(len(T.TIER_KS))])
        cq = T.as_normal(e["cq"][3])
        branch = C.build_branch(T.as_normal(e["icodes"][3]), list(range(144)), k, 3)
        feat, rec, tf = teacher_features(model, cq, branch, e["actual"])
        out, sf = student(feat, return_features=True)
        l1 = (out - e["gop"]).abs().mean()
        ss = T.ssim_loss(out, e["gop"]).mean()
        distill = 0.5 * (out - rec).square().mean()
        feat_loss = sum(F_mse(s, t[:, sel]) for F_mse, s, t, sel in (
            (nn.functional.mse_loss, sf[0], tf[0], student.sel_in),
            (nn.functional.mse_loss, sf[1], tf[1], student.sel2),
            (nn.functional.mse_loss, sf[2], tf[2], student.sel1),
        )) / 3
        loss = l1 + 0.5 * (1 - ss) + distill + 0.25 * feat_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        row = dict(step=step, loss=round(loss.item(), 6), l1=round(l1.item(), 6),
                   ssim=round(ss.item(), 6), distill=round(distill.item(), 6),
                   feat=round(feat_loss.item(), 6), train=f"{v}_g{g}", k=k)
        log["steps"].append(row)
        if step % 5 == 0:
            ev = eval_student(model, student, cache, f"step{step}")
            row["holdout"] = {v: [ev[v]["A"]["psnr"], ev[v]["A"]["ssim"], ev[v]["C"]["psnr"], ev[v]["C"]["ssim"]] for v in ev}
            print(f"[S4-3] step={step} loss={loss.item():.5f} "
                  f"A={row['holdout']['Johnny'][0]:.2f}/{row['holdout']['FourPeople'][0]:.2f}dB "
                  f"C={row['holdout']['Johnny'][2]:.2f}/{row['holdout']['FourPeople'][2]:.2f}dB", flush=True)
    log["elapsed_s"] = round(time.time() - t_start, 1)
    log["eval_after"] = eval_student(model, student, cache, "final")
    log["speed_after"] = measure_speed(model, student, cache)
    torch.save(student.state_dict(), HERE / "tune3_lite_spatial_decoder.pt")
    log["weights"] = "tune3_lite_spatial_decoder.pt"
    C.dump_json(HERE / "tune3_summary.json", log)
    print("[S4-3] done", log["elapsed_s"], "s speed_after=", log["speed_after"], flush=True)


if __name__ == "__main__":
    main()
