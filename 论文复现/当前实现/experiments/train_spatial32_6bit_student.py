"""Fine-tune spatial32c32 at 6 bits with optional optimized latent supervision."""

import argparse
from datetime import datetime
import importlib
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from evaluate_spatial32_clean import (load_stage1, measure, progress, quantized_levels,
                                     reconstruction_sse, refine_latent, summarize)
from experiment_paths import OUTPUTS, checkpoint_path, output_directory
from run_step58_subset import TrainingMix, open_subset
from spatial32_6bit_stream import (BITS, PAYLOAD_BYTES, codes_from_levels, decode_levels, pack_codes,
                                   quantizer_bounds, unpack_codes)
from spatial32_codec import NAME


def sample_tensors(sample, device):
    frames = sample["video"].to(device)
    mask = sample["valid_mask"].to(device).expand_as(frames)
    return frames, mask, int(mask.sum().item())


@torch.no_grad()
def prepare_teacher(args, runner, model, train, indices, out):
    bounds = quantizer_bounds(model)
    low, high = bounds
    targets = []
    rows = []
    temporary = out / "teacher.part"
    with temporary.open("wb") as stream:
        for index in progress(indices, "Teacher GOPs"):
            sample = train[index]
            x, mask, pixels = sample_tensors(sample, args.device)
            latent = model.to_latent(model.spatial_encoder(x))
            direct = quantized_levels(latent, model.quantizer, BITS)
            direct_sse = reconstruction_sse(model, direct, x, mask).item()
            scores, best = refine_latent(model, latent.clamp(low, high), x, mask, pixels, BITS,
                                         {args.teacher_steps: "final"}, args.teacher_lr, keep_levels=True)
            payload = pack_codes(codes_from_levels(best, bounds))
            target = unpack_codes(payload)
            if not torch.equal(decode_levels(target, bounds, args.device), best):
                raise RuntimeError("Saved teacher codes did not reproduce the optimized levels")
            stream.write(payload)
            targets.append(target)
            rows.append({"sequence": sample["sequence"], "start_frame": sample["start"], "rgb_samples": pixels,
                         "direct_sse": direct_sse, "teacher_sse": scores["final"][0]})
    packed = out / "teacher_6bit.bin"
    temporary.replace(packed)
    if packed.stat().st_size != len(rows) * PAYLOAD_BYTES:
        raise RuntimeError("Incorrect teacher payload size")
    pixels = sum(row["rgb_samples"] for row in rows)
    metrics = {"direct_psnr_db": runner.psnr(sum(row["direct_sse"] for row in rows) / pixels),
               "teacher_psnr_db": runner.psnr(sum(row["teacher_sse"] for row in rows) / pixels)}
    runner.write_json(out / "teacher.json", {"bounds": bounds, "steps": args.teacher_steps, "lr": args.teacher_lr,
                                              "bytes_per_gop": PAYLOAD_BYTES, "payload_sha256": runner.digest(packed),
                                              "metrics": metrics, "gops": rows})
    print(f"Teacher on training GOPs: {metrics['direct_psnr_db']:.3f} -> {metrics['teacher_psnr_db']:.3f} dB", flush=True)
    return targets


def save_checkpoint(path, model, epoch, score, config):
    temporary = path.with_suffix(".tmp")
    torch.save({"format": "individual_bottleneck_v1", "variant": NAME, "model": model.state_dict(),
                "epoch": epoch, "trained_quantizer_bits": BITS, "metrics": score, "data": config}, temporary)
    temporary.replace(path)


def train_student(args, runner, model, train, validation, indices, targets, config, out):
    # Keep the decoder and all running statistics in inference mode. The rounded
    # levels are used in the forward pass and the latent gradient uses an STE.
    trainable = list(model.spatial_encoder.parameters()) + list(model.to_latent.parameters())
    for parameter in trainable:
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(trainable, lr=args.lr)
    bounds = quantizer_bounds(model)
    order_generator = torch.Generator().manual_seed(args.seed)
    history = []
    best = -math.inf
    for epoch in range(args.epochs + 1):
        losses = []
        if epoch:
            order = torch.randperm(len(indices), generator=order_generator).tolist()
            for position in progress(order, f"Train {epoch}/{args.epochs}"):
                x, mask, pixels = sample_tensors(train[indices[position]], args.device)
                latent = model.to_latent(model.spatial_encoder(x))
                rounded = quantized_levels(latent.detach(), model.quantizer, BITS)
                received = rounded + (latent - latent.detach())
                loss = reconstruction_sse(model, received, x, mask) / pixels
                if targets is not None:
                    teacher = decode_levels(targets[position], bounds, args.device)
                    loss = loss + args.teacher_weight * F.smooth_l1_loss(latent, teacher, beta=.1)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite encoder training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.item())
        modes = {"6bit": 6}
        rows = measure(model, validation, runner, args.device, modes, BITS, {}, args.teacher_lr, f"Validation {epoch}")
        values = summarize(rows, runner.psnr, modes)["6bit"]
        record = {"epoch": epoch, "optimizer_updates": epoch * len(indices),
                  "train_loss": sum(losses) / len(losses) if losses else None, **values}
        history.append(record)
        if values["psnr_db"] > best:
            best = values["psnr_db"]
            save_checkpoint(out / "best.pt", model, epoch, values, config)
            runner.write_json(out / "best_validation.json", {"epoch": epoch, "metrics": values, "gops": rows})
        if epoch:
            save_checkpoint(out / "last.pt", model, epoch, values, config)
        runner.write_json(out / "history.json", history)
        print(f"Epoch {epoch}/{args.epochs}: validation {values['psnr_db']:.3f} dB, "
              f"P05 {values['p05_gop_psnr_db']:.3f} dB, best {best:.3f} dB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-subset", type=Path, required=True, action="append")
    parser.add_argument("--evaluation-subset", type=Path, required=True)
    parser.add_argument("--teacher-gops", type=int, default=96)
    parser.add_argument("--teacher-steps", type=int, default=64)
    parser.add_argument("--teacher-lr", type=float, default=.05)
    parser.add_argument("--teacher-weight", type=float, default=.005,
                        help="Latent supervision weight; zero trains a reconstruction-only control")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "spatial32_6bit_student")
    args = parser.parse_args()
    if min(args.teacher_gops, args.teacher_steps, args.epochs) < 1 or args.seed < 0:
        parser.error("GOP count, search steps and epochs must be positive, with a nonnegative seed")
    if not all(math.isfinite(value) and value > 0 for value in (args.lr, args.teacher_lr)):
        parser.error("Learning rates must be finite and positive")
    if not math.isfinite(args.teacher_weight) or args.teacher_weight < 0:
        parser.error("Teacher weight must be finite and nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    checkpoint = checkpoint_path(args.checkpoint)
    runner, model, saved = load_stage1(checkpoint, args.device)
    if saved["variant"] != NAME:
        parser.error(f"Use a {NAME} checkpoint")
    torch.manual_seed(args.seed)

    dataset_type = importlib.import_module("46_reds_multivideo_ablation").DeterministicCropDataset
    train_sets = [open_subset(dataset_type, path / "sharp_subset.zip", path / "manifest.json", "train", full_frame=True)
                  for path in args.train_subset]
    try:
        train = TrainingMix(train_sets)
        path = args.evaluation_subset
        validation = open_subset(dataset_type, path / "sharp_subset.zip", path / "manifest.json", "val", full_frame=True)
        try:
            indices = np.linspace(0, len(train) - 1, min(len(train), args.teacher_gops), dtype=int).tolist()
            out = output_directory(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            out.mkdir(parents=True, exist_ok=False)
            print(f"Output {out}", flush=True)
            config = {"parent_checkpoint": str(checkpoint), "parent_sha256": runner.digest(checkpoint),
                      "train": train.description(), "validation": validation.description(), "train_gop_indices": indices,
                      "teacher_gop_indices": indices if args.teacher_weight else [],
                      "teacher_steps": args.teacher_steps, "teacher_lr": args.teacher_lr,
                      "teacher_weight": args.teacher_weight, "epochs": args.epochs, "lr": args.lr, "seed": args.seed,
                      "evaluation_bits": BITS, "frozen_decoder": True,
                      "objective": "rgb_mse_and_teacher_latents" if args.teacher_weight else "rgb_mse"}
            runner.write_json(out / "config.json", config)
            targets = prepare_teacher(args, runner, model, train, indices, out) if args.teacher_weight else None
            train_student(args, runner, model, train, validation, indices, targets, config, out)
        finally:
            validation.close()
    finally:
        for dataset in train_sets:
            dataset.close()


if __name__ == "__main__":
    main()
