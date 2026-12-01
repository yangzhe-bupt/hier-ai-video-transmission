"""Compare direct encoding and 6-bit feature optimization with a fixed decoder."""

import argparse
import csv
from datetime import datetime
import importlib
import math
from pathlib import Path
import sys

import cv2
import torch

from evaluate_6bit_packet_erasure import decode_video, load_codec
from evaluate_spatial32_clean import progress, refine_latent, summarize
from experiment_paths import HERE, OUTPUTS, PROJECT, output_directory
from spatial32_6bit_stream import BITS
from udp_spatial32_adaptive import open_video


@torch.no_grad()
def measure(model, data, variant, psnr, device, steps, lr):
    rows = []
    snapshots = {0: "direct", **{step: f"step_{step}" for step in steps}}

    def decode(levels):
        return decode_video(model, levels, variant)

    for sample in progress(data, "Common32 6-bit feature search"):
        x = sample["video"].unsqueeze(0).to(device)
        mask = sample["valid_mask"].unsqueeze(0).to(device).expand_as(x)
        pixels = int(mask.sum().item())
        common, residual, _ = model.encode_features(x)
        levels = torch.cat((common, residual), dim=1).squeeze(0)
        payload_bytes = (levels.numel() * BITS + 7) // 8
        scores, _ = refine_latent(model, levels, x, mask, pixels, BITS, snapshots, lr,
                                  quantizer=model.common_quantizer, decode=decode)
        for name, (sse, elapsed) in scores.items():
            rows.append({"start_frame": sample["start"], "precision": name, "sse": sse,
                         "rgb_samples": pixels, "psnr_db": psnr(sse / pixels),
                         "latent_bytes_per_gop": payload_bytes, "decode_and_search_seconds": elapsed})
    return rows, summarize(rows, psnr, snapshots.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--variant", choices=("mstvsclike_common32", "mstvsclike_common32_wide_detail"),
                        default="mstvsclike_common32")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-gops", type=int, default=75)
    parser.add_argument("--steps", type=int, nargs="+", default=[32, 96])
    parser.add_argument("--lr", type=float, default=.05)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "mstvsclike_common32_mobile_refinement")
    args = parser.parse_args()
    if args.max_gops < 1 or min(args.steps) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("GOP count, optimization steps and learning rate must be positive")
    if args.start_frame < 0:
        parser.error("Start frame must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    sys.path[:0] = [str(HERE.parent), str(PROJECT / "tools"), str(PROJECT / "step")]
    runner = importlib.import_module("stage1_codec")
    codec = importlib.import_module("40_residual_full_codec")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    variant = args.variant
    model, checkpoint = load_codec(runner, codec, args.checkpoint, variant, args.device)
    data, source = open_video(runner, args.video, args.max_gops, start_frame=args.start_frame)
    directory = output_directory(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory.mkdir(parents=True, exist_ok=False)
    print(f"Output {directory}", flush=True)
    rows, summary = measure(model, data, variant, runner.psnr, args.device, sorted(set(args.steps)), args.lr)
    with (directory / "per_gop.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    runner.write_json(directory / "comparison.json", {
        "variant": variant, "checkpoint": str(checkpoint), "source": source,
        "packet_loss": 0, "bits": BITS, "refine_lr": args.lr, "results": summary,
    })
    for name, stats in summary.items():
        print(f"{name}: {stats['psnr_db']:.4f} dB, P05 {stats['p05_gop_psnr_db']:.4f} dB, "
              f"{stats['gops_ge_27']}/{stats['gops']} GOPs >= 27 dB, "
              f"median {stats['median_decode_and_search_seconds']:.3f} s/GOP", flush=True)


if __name__ == "__main__":
    main()
