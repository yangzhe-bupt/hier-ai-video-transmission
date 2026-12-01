"""Measure no-loss reconstruction across the same three hard video windows."""

import argparse
import csv
from datetime import datetime
import importlib
from pathlib import Path
import sys

import cv2
import torch
from torch.utils.data import DataLoader

from experiment_paths import HERE, OUTPUTS, PROJECT, output_directory
from udp_3bit_wide_loopback import WIDE_CHECKPOINT
from udp_common32_burst_comparison import HARD_WINDOWS
from udp_spatial32_adaptive import open_video


WIDE_4BIT = OUTPUTS / (
    "mstvsclike_common32_wide_4bit_finetune/20261130_181821/training/20261130_181826_271947/"
    "mstvsclike_common32_wide_detail/best.pt"
)
WIDE_6BIT = OUTPUTS / (
    "mstvsclike_common32_wide_full_ft5e6/20261130_130550/training/20261130_130609_514909/"
    "mstvsclike_common32_wide_detail/best.pt"
)


def load_profiles(runner, codec, args):
    profiles = (("wide_3bit", 3, 3, args.wide_3bit), ("wide_4bit", 4, 4, args.wide_4bit),
                ("wide_6bit", 6, 6, args.wide_6bit), ("wide_8bit_eval", 8, 6, args.wide_6bit))
    result = {}
    for name, bits, trained_bits, path in profiles:
        path = path.resolve(strict=True)
        state = torch.load(path, map_location="cpu", weights_only=True)
        variant = runner.COMMON32_WIDE_VARIANT
        if (state.get("format") != "individual_bottleneck_v1" or state.get("variant") != variant
                or runner.checkpoint_precision(state) != trained_bits):
            raise ValueError(f"Checkpoint mismatch for {name}: {path}")
        model = runner.build_model(codec, variant)
        runner.configure_precision(model, bits)
        model.load_state_dict(state["model"], strict=True)
        budget = runner.feature_budget(variant, bits)
        result[name] = (model.to(args.device).eval().requires_grad_(False), path, trained_bits, budget)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wide-3bit", type=Path, default=WIDE_CHECKPOINT)
    parser.add_argument("--wide-4bit", type=Path, default=WIDE_4BIT)
    parser.add_argument("--wide-6bit", type=Path, default=WIDE_6BIT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "mstvsclike_common32_wide_hard_quality")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    sys.path[:0] = [str(PROJECT / "tools"), str(PROJECT / "step"), str(HERE)]
    runner = importlib.import_module("stage1_codec")
    codec = importlib.import_module("40_residual_full_codec")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    profiles = load_profiles(runner, codec, args)
    output = output_directory(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output {output}", flush=True)
    report = {"packet_loss": 0, "psnr_threshold_db": 27, "results": []}
    per_gop = []
    for video, start in HARD_WINDOWS:
        path = PROJECT / "data" / video
        data, source = open_video(runner, path, 24, start_frame=start)
        if len(data) != 24:
            raise ValueError(f"Expected 24 GOPs from {path} starting at {start}")
        loader = DataLoader(data, batch_size=1, shuffle=False)
        for name, (model, checkpoint, trained_bits, budget) in profiles.items():
            metrics, rows = runner.evaluate(model, loader, args.device)
            passed = sum(row["psnr_db"] >= report["psnr_threshold_db"] for row in rows)
            summary = {"video": video, "first_source_frame": start, "profile": name,
                       "checkpoint": str(checkpoint), "trained_bits": trained_bits,
                       "bits": budget["quantization_bits"], "feature_kib_per_gop": budget["feature_bytes_per_gop"] // 1024,
                       **metrics, "gops_at_or_above_27_db": passed}
            report["results"].append({**summary, "source": source})
            per_gop.extend({"video": video, "profile": name, **row} for row in rows)
            print(f"{video} {name}: {metrics['psnr_db']:.3f} dB, {passed}/{len(rows)} GOPs >= 27 dB", flush=True)
        runner.write_json(output / "comparison.json", report)
    summary_rows = [{key: value for key, value in row.items() if key != "source"} for row in report["results"]]
    for name, rows in (("comparison.csv", summary_rows), ("per_gop.csv", per_gop)):
        with (output / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
