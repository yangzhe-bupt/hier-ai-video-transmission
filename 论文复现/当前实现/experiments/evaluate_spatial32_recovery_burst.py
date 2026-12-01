"""Compare IID and contiguous erasures with matched packet counts per GOP."""

import argparse
from datetime import datetime
import hashlib
import importlib
import json
from pathlib import Path
import sys

import cv2
import torch

from experiment_paths import OUTPUTS, checkpoint_path, output_directory
from run_step58_subset import HERE, PROJECT, open_subset
from spatial32_codec import NAME, register
from train_spatial32_recovery import Recovery, evaluate, packet_layout, summarize


def load_models(checkpoint, device, codec, runner):
    config = json.loads((checkpoint.parent / "config.json").read_text(encoding="utf-8"))
    if config["smoke"]:
        raise ValueError("Use a recovery checkpoint from a full training run")
    stage1_path = checkpoint_path(config["stage1_checkpoint"])
    if hashlib.sha256(stage1_path.read_bytes()).hexdigest() != config["stage1_sha256"]:
        raise ValueError("Stage I differs from the checkpoint used during recovery training")
    saved = torch.load(stage1_path, map_location="cpu", weights_only=True)
    if saved["variant"] != NAME:
        raise ValueError(f"Expected {NAME}")
    model = runner.build_model(codec, NAME)
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval().requires_grad_(False)
    recovery = Recovery().to(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    recovery.load_state_dict(state["recovery"], strict=True)
    recovery.eval().requires_grad_(False)
    config["stage1_checkpoint"] = str(stage1_path)
    return model, recovery, config, state["epoch"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery-checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "spatial32_recovery_burst")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    sys.path[:0] = [str(PROJECT / "tools"), str(PROJECT / "step")]
    runner = importlib.import_module("stage1_codec")
    codec = importlib.import_module("40_residual_full_codec")
    dataset_type = importlib.import_module("46_reds_multivideo_ablation").DeterministicCropDataset
    register(runner)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    args.recovery_checkpoint = checkpoint_path(args.recovery_checkpoint)
    model, recovery, config, epoch = load_models(args.recovery_checkpoint, args.device, codec, runner)
    layout = packet_layout()
    seeds = (42,) if args.smoke else (42, 43, 44)
    rates = (0.0, 0.05, 0.10, 0.20)
    out = output_directory(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(f"Output {out.resolve()}", flush=True)
    report = {
        "stage1_checkpoint": config["stage1_checkpoint"],
        "recovery_checkpoint": str(args.recovery_checkpoint.resolve()),
        "recovery_epoch": epoch, "seeds": seeds, "smoke": args.smoke,
        "payload_bytes_3bit_per_gop": config["payload_bytes_3bit_per_gop"],
        "burst_definition": "One circular run of consecutive packet IDs per GOP, with the same loss count as IID",
        "evaluations": [],
    }
    for index, subset in enumerate(("test_12x2", "test_6x4")):
        path = HERE / subset
        data = open_subset(dataset_type, path / "sharp_subset.zip", path / "manifest.json", "val")
        common = (model, recovery, data, layout, args.device, seeds, index, rates, 1 if args.smoke else None)
        iid = evaluate(*common)
        burst = evaluate(*common, burst=True)
        comparison_keys = ("sequence", "start", "seed", "rate", "lost_packets", "packets", "pixels")
        if any(tuple(a[key] for key in comparison_keys) != tuple(b[key] for key in comparison_keys)
               for a, b in zip(iid, burst, strict=True)):
            raise RuntimeError("IID and burst comparison used unmatched GOPs or loss counts")
        data.close()
        trial = {"subset": subset, "iid": summarize(iid, runner.psnr), "burst": summarize(burst, runner.psnr)}
        report["evaluations"].append(trial)
        runner.write_json(out / f"{subset}_per_gop.json", {"iid": iid, "burst": burst})
        runner.write_json(out / "comparison.json", report)
        for mode in ("iid", "burst"):
            for row in trial[mode]:
                print(f"{subset} {mode} loss={row['nominal_loss_rate']:.0%} "
                      f"{row['zero_fill_psnr_db']:.2f} -> {row['recovery_psnr_db']:.2f} dB, "
                      f">=27 dB: {row['zero_fill_ge_27']} -> {row['recovery_ge_27']}/{row['gop_trials']}",
                      flush=True)


if __name__ == "__main__":
    main()
