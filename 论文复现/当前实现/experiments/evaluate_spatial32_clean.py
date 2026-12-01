"""Measure clean Stage I reconstruction at several latent precisions."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta
import importlib
import math
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

from experiment_paths import HERE, OUTPUTS, PROJECT, checkpoint_path, output_directory
from run_step58_subset import open_full_archive, open_subset
from spatial32_codec import VARIANT_CHANNELS, register


MODES = {"3bit": 3, "4bit": 4, "8bit": 8, "clipped_float32": 32, "float32": 32}
PRECISIONS = MODES | {"6bit": 6}
INTEGER_MODES = ("3bit", "4bit", "6bit", "8bit")


def progress(samples, label):
    total = len(samples)
    started = last_update = perf_counter()
    terminal = sys.stderr.isatty()
    interval = 1 if terminal else 10
    for completed, sample in enumerate(samples, start=1):
        yield sample
        now = perf_counter()
        if completed not in (1, total) and now - last_update < interval:
            continue
        eta = str(timedelta(seconds=round((now - started) * (total - completed) / completed)))
        width = 20
        filled = width * completed // total
        bar = "#" * filled + "-" * (width - filled)
        line = f"{label} [{bar}] {completed:{len(str(total))}d}/{total} {completed / total:6.1%} ETA {eta:>8}"
        # In a log, retain occasional snapshots as separate lines.
        print(("\r" if terminal else "") + line, file=sys.stderr, flush=True,
              end="\n" if not terminal or completed == total else "")
        last_update = now


def masked_sse(reconstruction, target, mask):
    error = (reconstruction - target).square()
    if mask is not None:
        error = error.masked_fill(~mask, 0)
    return error.sum(dtype=torch.float64)


def reconstruction_sse(model, received, target, mask):
    reconstruction = model.spatial_decoder(model.from_latent(received)).reshape_as(target)
    return masked_sse(reconstruction, target, mask)


def quantized_levels(latent, quantizer, bits):
    if bits == quantizer.bits:
        return quantizer(latent)
    low, high = quantizer.min_value, quantizer.max_value
    step = (high - low) / (2**bits - 1)
    return ((latent.clamp(low, high) - low) / step).round() * step + low


@torch.enable_grad()
def refine_latent(model, clipped, target, mask, pixels, bits, checkpoints, lr, *, keep_levels=False,
                  quantizer=None, decode=None, objective=None):
    started = perf_counter()
    if quantizer is None:
        quantizer = model.quantizer
    latent = clipped.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([latent], lr=lr)
    final_step = max(checkpoints)
    results = {}
    best_sse = math.inf
    best_objective = math.inf
    best_levels = None
    for step in range(final_step + 1):
        with torch.no_grad():
            rounded = quantized_levels(latent, quantizer, bits)
        # Decode the actual discrete levels while passing gradients to the latent.
        received = rounded + (latent - latent.detach())
        if decode is None:
            sse = reconstruction_sse(model, received, target, mask)
        else:
            sse = masked_sse(decode(received), target, mask)
        loss = sse if objective is None else objective(received, sse)
        score = sse.item()
        objective_score = score if objective is None else loss.item()
        if not math.isfinite(score) or not math.isfinite(objective_score):
            raise RuntimeError("Non-finite error during latent refinement")
        if objective_score < best_objective:
            best_objective = objective_score
            best_sse = score
            if keep_levels:
                best_levels = rounded
        if step in checkpoints:
            results[checkpoints[step]] = (best_sse, perf_counter() - started)
        if step == final_step:
            break
        optimizer.zero_grad(set_to_none=True)
        (loss / pixels).backward()
        optimizer.step()
        with torch.no_grad():
            latent.clamp_(quantizer.min_value, quantizer.max_value)
    return results, best_levels


@torch.no_grad()
def measure(model, data, runner, device, modes, refine_bits, checkpoints, refine_lr, label):
    quantizer = model.quantizer
    low, high = quantizer.min_value, quantizer.max_value
    rows = []
    for sample in progress(data, label):
        x = sample["video"].to(device)
        latent = model.to_latent(model.spatial_encoder(x))
        clipped = latent.clamp(low, high)
        mask = sample.get("valid_mask")
        if mask is not None:
            mask = mask.to(device).expand_as(x)
        pixels = x.numel() if mask is None else mask.sum().item()
        saturated = ((latent < low) | (latent > high)).float().mean().item()
        scores = {}
        for mode, bits in modes.items():
            started = perf_counter()
            if bits < 32:
                received = quantized_levels(latent, quantizer, bits)
            else:
                received = latent if mode == "float32" else clipped
            sse = reconstruction_sse(model, received, x, mask).item()
            scores[mode] = (sse, perf_counter() - started)
        if checkpoints:
            refined_scores, _ = refine_latent(model, clipped, x, mask, pixels, refine_bits, checkpoints, refine_lr)
            scores.update(refined_scores)
        for mode, (sse, elapsed) in scores.items():
            bits = modes.get(mode, refine_bits)
            if not math.isfinite(sse):
                raise RuntimeError(f"Non-finite reconstruction error for {sample['sequence']} ({mode})")
            rows.append({
                "sequence": sample["sequence"], "start_frame": int(sample["start"]),
                "precision": mode, "latent_bytes_per_gop": (latent.numel() * bits + 7) // 8,
                "outside_quantizer_range_fraction": saturated, "sse": sse, "rgb_samples": pixels,
                "psnr_db": runner.psnr(sse / pixels), "decode_and_search_seconds": elapsed,
            })
    return rows


def summarize(rows, psnr, modes):
    results = {}
    for mode in modes:
        selected = [row for row in rows if row["precision"] == mode]
        scores = [row["psnr_db"] for row in selected]
        results[mode] = {
            "psnr_db": psnr(sum(row["sse"] for row in selected) / sum(row["rgb_samples"] for row in selected)),
            "p05_gop_psnr_db": float(np.percentile(scores, 5)),
            "latent_bytes_per_gop": selected[0]["latent_bytes_per_gop"],
            "gops": len(selected),
            "gops_ge_27": sum(score >= 27 for score in scores),
            "median_decode_and_search_seconds": float(np.median([row["decode_and_search_seconds"] for row in selected])),
        }
    return results


def load_stage1(checkpoint, device):
    sys.path[:0] = [str(HERE.parent), str(PROJECT / "tools"), str(PROJECT / "step")]
    runner = importlib.import_module("stage1_codec")
    codec = importlib.import_module("40_residual_full_codec")
    register(runner)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    variant = saved.get("variant")
    if saved.get("format") != "individual_bottleneck_v1" or variant not in VARIANT_CHANNELS:
        raise ValueError(f"Expected a Stage I checkpoint for {', '.join(VARIANT_CHANNELS)}")
    model = runner.build_model(codec, variant)
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval().requires_grad_(False)
    return runner, model, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--video", action="append", type=Path, help="Repeat for multiple video files; default: 01, 02, 03")
    parser.add_argument("--max-gops", type=int, default=120, help="Maximum GOPs per source video")
    parser.add_argument("--video-sampling", choices=("first", "even"), default="first",
                        help="Read consecutive GOPs from the start or sample across the full video")
    parser.add_argument("--precision", action="append", choices=tuple(PRECISIONS),
                        help="Repeat to select precisions; default: 3bit, 4bit, 8bit and both float32 modes")
    parser.add_argument("--refine-steps", type=int, default=0,
                        help="Also try encoder-side latent optimization at a fixed precision")
    parser.add_argument("--refine-precision", choices=INTEGER_MODES, default="3bit")
    parser.add_argument("--refine-checkpoints", type=int, nargs="+", default=[],
                        help="Report quality at intermediate search steps in the same run")
    parser.add_argument("--refine-lr", type=float, default=.025)
    reds = parser.add_mutually_exclusive_group()
    reds.add_argument("--reds", action="store_true", help="Also evaluate both existing REDS subsets using center crops")
    reds.add_argument("--reds-subset", type=Path, help="Evaluate full frames from a directory with sharp_subset.zip and manifest.json")
    reds.add_argument("--reds-archive", type=Path, help="Evaluate full frames from the completed official val_sharp.zip")
    parser.add_argument("--reds-gops-per-sequence", type=int, default=25,
                        help="Evenly spaced GOPs per sequence for --reds-archive; default: all 25")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "spatial32_clean_precision")
    args = parser.parse_args()
    if args.max_gops < 1:
        parser.error("max-gops must be positive")
    if not 1 <= args.reds_gops_per_sequence <= 25:
        parser.error("reds-gops-per-sequence must be between 1 and 25")
    if args.reds_gops_per_sequence != 25 and not args.reds_archive:
        parser.error("reds-gops-per-sequence requires --reds-archive")
    if args.reds_archive and not args.reds_archive.is_file():
        parser.error(f"Missing completed REDS archive: {args.reds_archive}")
    if args.refine_steps < 0 or not math.isfinite(args.refine_lr) or args.refine_lr <= 0:
        parser.error("Refinement steps must be nonnegative and its learning rate positive and finite")
    if any(not 0 < step < args.refine_steps for step in args.refine_checkpoints):
        parser.error("Each intermediate checkpoint must be positive and less than --refine-steps")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    modes = {mode: PRECISIONS[mode] for mode in (args.precision or MODES)}
    refine_bits = PRECISIONS[args.refine_precision]
    refinement_mode = f"{args.refine_precision}_refined"
    checkpoints = {step: f"{refinement_mode}_{step}" for step in sorted(set(args.refine_checkpoints))}
    if args.refine_steps:
        modes.setdefault(args.refine_precision, refine_bits)
        checkpoints[args.refine_steps] = refinement_mode
    report_modes = [*modes, *checkpoints.values()]

    checkpoint = checkpoint_path(args.checkpoint)
    try:
        runner, model, saved = load_stage1(checkpoint, args.device)
    except ValueError as error:
        parser.error(str(error))
    preprocess = importlib.import_module("57_full_frame_preprocessing").frames_to_full_gop

    out = output_directory(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output {out}", flush=True)
    report = {
        "checkpoint": str(checkpoint), "checkpoint_epoch": saved["epoch"], "variant": saved["variant"],
        "packet_loss": 0, "bits_include_packet_headers": False,
        "psnr": "10*log10(1/MSE) over pooled valid RGB samples per source",
        "quantizer_bounds": [model.quantizer.min_value, model.quantizer.max_value],
        "latent_refinement": {"steps": args.refine_steps, "lr": args.refine_lr, "precision": args.refine_precision,
                              "checkpoint_modes": checkpoints},
        "sources": [],
    }
    rows = []
    videos = args.video or []
    if not (videos or args.reds_archive or args.reds_subset):
        videos = [PROJECT / "data" / f"{index:02d}.mp4" for index in (1, 2, 3)]
    reds_inputs = []
    if args.reds:
        reds_inputs = [(HERE / name / "sharp_subset.zip", HERE / name / "manifest.json", False)
                       for name in ("test_12x2", "test_6x4")]
    elif args.reds_subset:
        reds_inputs = [(args.reds_subset / "sharp_subset.zip", args.reds_subset / "manifest.json", True)]
    elif args.reds_archive:
        reds_inputs = [(args.reds_archive, None, True)]
    total_sources = len(videos) + len(reds_inputs)
    for source_number, video in enumerate(videos, start=1):
        video = video.resolve(strict=True)
        frame_count = runner.video_frame_count(video)
        if args.video_sampling == "even":
            starts = runner.even_starts(0, frame_count, args.max_gops)
        else:
            starts = range(0, 4 * min(frame_count // 4, args.max_gops), 4)
        label = f"[{source_number}/{total_sources}] {video.name}"
        print(f"{label}: reading {len(starts)} GOPs from {frame_count} frames", file=sys.stderr, flush=True)
        data = runner.VideoGops(video, starts, preprocess)
        result = measure(model, data, runner, args.device, modes, refine_bits, checkpoints, args.refine_lr, label)
        report["sources"].append({"source": str(video), "first_frame": starts[0], "last_frame": starts[-1] + 3,
                                  "sampling": args.video_sampling, "frames": 4 * len(starts),
                                  "input": "aspect-ratio resize and pad to 256x256",
                                  "metrics": summarize(result, runner.psnr, report_modes)})
        rows.extend(result)
    if reds_inputs:
        dataset_type = importlib.import_module("46_reds_multivideo_ablation").DeterministicCropDataset
        for source_number, (archive, manifest, full_frame) in enumerate(reds_inputs, start=len(videos) + 1):
            if manifest:
                name = archive.parent.name
                data = open_subset(dataset_type, archive, manifest, "val", full_frame=full_frame)
            else:
                name = archive.name
                data = open_full_archive(dataset_type, archive, "val", full_frame=True,
                                         gops_per_sequence=args.reds_gops_per_sequence)
            try:
                label = f"[{source_number}/{total_sources}] {name}"
                result = measure(model, data, runner, args.device, modes, refine_bits, checkpoints, args.refine_lr, label)
                by_sequence = defaultdict(list)
                for row in result:
                    by_sequence[row["sequence"]].append(row)
                report["sources"].append({
                    "source": name, "archive": str(archive.resolve()),
                    "input": "aspect-ratio resize and pad to 256x256" if full_frame else "256x256 center crop",
                    "manifest": str(manifest.resolve()) if manifest else None,
                    "metrics": summarize(result, runner.psnr, report_modes),
                    "sequences": {sequence: summarize(item_rows, runner.psnr, report_modes)
                                  for sequence, item_rows in by_sequence.items()},
                })
                rows.extend(result)
            finally:
                data.close()

    with (out / "per_gop.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    runner.write_json(out / "comparison.json", report)
    for source in report["sources"]:
        results = "  ".join(f"{mode}={metrics['psnr_db']:.3f}" for mode, metrics in source["metrics"].items())
        print(f"{Path(source['source']).name}: {results} dB", flush=True)


if __name__ == "__main__":
    main()
