"""Compare RGB-only sender training with supervision from optimized 6-bit features."""

import argparse
from datetime import datetime
import importlib
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from evaluate_6bit_packet_erasure import load_codec
from evaluate_spatial32_clean import masked_sse, progress, refine_latent
from evaluate_wide_hard_windows import WIDE_6BIT
from experiment_paths import HERE, OUTPUTS, PROJECT, output_directory
from run_step58_subset import open_full_archive
from udp_common32_burst_comparison import HARD_WINDOWS
from udp_spatial32_adaptive import open_video


BITS = 6
SENDER_MODULES = ("spatial_encoder", "to_latent", "detail_encoder", "encoder_context", "common_delta")


class StraightThroughQuantizer(nn.Module):
    def __init__(self, quantizer):
        super().__init__()
        self.quantizer = quantizer

    def forward(self, values):
        clipped = values.clamp(self.quantizer.min_value, self.quantizer.max_value)
        return self.quantizer(clipped.detach()) + (clipped - clipped.detach())


def features(codec, x):
    common, residual, _ = codec.encode_features(x)
    return torch.cat((common, residual), dim=1)


def decode(codec, levels):
    return codec.decode_features(levels[:, :1], levels[:, 1:])[0]


@torch.no_grad()
def cache_teacher(args, model, dataset, psnr):
    examples = []
    total_pixels = 0
    direct_sse = 0.0
    teacher_sse = 0.0
    for index in progress(range(len(dataset)), "Optimize REDS training features"):
        sample = dataset[index]
        video = sample["video"].unsqueeze(0)
        mask = sample["valid_mask"].unsqueeze(0)
        x = video.to(args.device)
        valid = mask.to(args.device).expand_as(x)
        pixels = int(valid.sum().item())
        levels = features(model, x)
        scores, best = refine_latent(model, levels, x, valid, pixels, BITS,
                                     {0: "direct", args.teacher_steps: "teacher"}, args.teacher_lr,
                                     keep_levels=True, quantizer=model.common_quantizer,
                                     decode=lambda received: decode(model, received))
        total_pixels += pixels
        direct_sse += scores["direct"][0]
        teacher_sse += scores["teacher"][0]
        examples.append((video.mul(255).round().byte(), mask, best.cpu()))
    return examples, {"gops": len(examples), "direct_psnr_db": psnr(direct_sse / total_pixels),
                      "teacher_psnr_db": psnr(teacher_sse / total_pixels)}


def enable_sender_training(runner, model):
    model.eval().requires_grad_(False)
    keys = tuple(model.state_dict())
    for name in runner.quantizer_names(model):
        quantizer = getattr(model, name)
        setattr(model, name, StraightThroughQuantizer(quantizer).eval())
    if tuple(model.state_dict()) != keys:
        raise RuntimeError("Quantization wrapper changed Stage I checkpoint keys")
    parameters = []
    for name in SENDER_MODULES:
        module = getattr(model, name).requires_grad_(True)
        parameters.extend(module.parameters())
    return parameters


def train_epoch(args, model, examples, optimizer, parameters, weight, epoch, label):
    rng = np.random.default_rng([args.seed, epoch])
    total = 0.0
    for index in progress(rng.permutation(len(examples)), f"Train {label} {epoch}/{args.epochs}"):
        video, mask, teacher = examples[index]
        x = video.to(args.device, dtype=torch.float32).div_(255)
        valid = mask.to(args.device).expand_as(x)
        levels = features(model, x)
        loss = masked_sse(decode(model, levels), x, valid) / valid.sum()
        if weight:
            loss = loss + weight * F.smooth_l1_loss(levels, teacher.to(args.device), beta=.1)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss for {label}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        total += loss.item()
    return total / len(examples)


def save_best(path, model, epoch, variant, metrics):
    temporary = path.with_suffix(".tmp")
    torch.save({"format": "individual_bottleneck_v1", "variant": variant, "quantization_bits": BITS,
                "model": model.state_dict(), "epoch": epoch, "metrics": metrics}, temporary)
    temporary.replace(path)


def train_arm(args, runner, model, examples, validation, weight, name, directory):
    directory.mkdir()
    parameters = enable_sender_training(runner, model)
    optimizer = torch.optim.Adam(parameters, lr=args.lr)
    best = math.inf
    history = []
    checkpoint = directory / "best.pt"
    for epoch in range(args.epochs + 1):
        train_loss = train_epoch(args, model, examples, optimizer, parameters, weight, epoch, name) if epoch else None
        scores, rows = runner.evaluate(model, validation, args.device)
        if scores["mse"] < best:
            best = scores["mse"]
            save_best(checkpoint, model, epoch, runner.COMMON32_WIDE_VARIANT, scores)
            runner.write_metrics(directory, scores, rows)
        history.append({"epoch": epoch, "train_loss": train_loss, **scores})
        runner.write_json(directory / "history.json", history)
        print(f"{name} epoch {epoch}/{args.epochs}: {scores['psnr_db']:.3f} dB", flush=True)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=WIDE_6BIT)
    parser.add_argument("--reds-root", type=Path, default=Path(r"D:\Datasets\REDS"))
    parser.add_argument("--teacher-steps", type=int, default=16)
    parser.add_argument("--teacher-lr", type=float, default=.05)
    parser.add_argument("--teacher-weight", type=float, default=.01)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "mstvsclike_common32_wide_feature_distillation")
    args = parser.parse_args()
    if min(args.epochs, args.teacher_steps) < 1 or args.seed < 0:
        parser.error("Expected positive epochs and teacher steps, and a nonnegative seed")
    if any(not math.isfinite(value) or value <= 0 for value in (args.lr, args.teacher_lr, args.teacher_weight)):
        parser.error("Learning rates and teacher weight must be positive and finite")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    sys.path[:0] = [str(PROJECT / "tools"), str(PROJECT / "step"), str(HERE)]
    runner = importlib.import_module("stage1_codec")
    codec = importlib.import_module("40_residual_full_codec")
    dataset_type = importlib.import_module("46_reds_multivideo_ablation").DeterministicCropDataset
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    variant = runner.COMMON32_WIDE_VARIANT
    initial, parent = load_codec(runner, codec, args.checkpoint, variant, args.device)
    train = open_full_archive(dataset_type, args.reds_root / "train_sharp.zip", "train", full_frame=True, gops_per_sequence=1)
    selection = open_full_archive(dataset_type, args.reds_root / "val_sharp.zip", "val", full_frame=True, gops_per_sequence=3)
    output = output_directory(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output {output}", flush=True)
    runner.write_json(output / "config.json", {"parent": str(parent), "parent_sha256": runner.digest(parent),
                      "train": train.description(), "selection": selection.description(),
                      "sender_modules": SENDER_MODULES, "feature_bytes_per_gop": runner.feature_budget(variant, BITS)["feature_bytes_per_gop"],
                      "epochs": args.epochs, "lr": args.lr, "seed": args.seed, "teacher_steps": args.teacher_steps,
                      "teacher_lr": args.teacher_lr, "teacher_weight": args.teacher_weight})
    checkpoints = {"initial": parent}
    try:
        examples, summary = cache_teacher(args, initial, train, runner.psnr)
        runner.write_json(output / "teacher.json", summary)
        print(f"Teacher on training GOPs: {summary['direct_psnr_db']:.3f} -> {summary['teacher_psnr_db']:.3f} dB", flush=True)
        loader = DataLoader(selection, batch_size=1, shuffle=False)
        for name, weight in (("rgb_only", 0), ("distilled", args.teacher_weight)):
            torch.manual_seed(args.seed)
            model, _ = load_codec(runner, codec, parent, variant, args.device)
            checkpoints[name] = train_arm(args, runner, model, examples, loader, weight, name, output / name)
    finally:
        train.close()
        selection.close()

    hardest_name, hardest_start = HARD_WINDOWS[-1]
    videos = ((PROJECT / "data" / hardest_name, hardest_start, 24),
              (Path(r"D:\Datasets\Xiph\derf_cif\mobile_cif.y4m"), 0, 75))
    results = []
    for path, start, limit in videos:
        data, source = open_video(runner, path, limit, start_frame=start)
        loader = DataLoader(data, batch_size=1, shuffle=False)
        for name, checkpoint in checkpoints.items():
            model, _ = load_codec(runner, codec, checkpoint, variant, args.device)
            scores, rows = runner.evaluate(model, loader, args.device)
            passed = sum(row["psnr_db"] >= 27 for row in rows)
            results.append({"video": path.name, "start_frame": start, "model": name, "checkpoint": str(checkpoint),
                            "gops_at_or_above_27_db": passed, **scores, "source": source})
            print(f"{path.name} {name}: {scores['psnr_db']:.3f} dB, {passed}/{len(rows)} GOPs >= 27 dB", flush=True)
        runner.write_json(output / "comparison.json", {"packet_loss": 0, "results": results})


if __name__ == "__main__":
    main()
