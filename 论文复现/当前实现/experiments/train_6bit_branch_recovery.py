"""Train matched receiver-only 2D/3D recovery modules for the two 6-bit codecs."""

import argparse
import csv
from datetime import datetime
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from evaluate_6bit_packet_erasure import (INTERLEAVE_SEED, PACKET_COUNT, PACKET_PAYLOAD_BYTES, decode_video,
                                         encode_levels, evaluate, load_codec, packet_cases, packet_layout, summarize)
from evaluate_spatial32_clean import progress
from experiment_paths import HERE, OUTPUTS, PROJECT, output_directory
from run_step58_subset import TrainingMix, open_full_archive, open_subset
from spatial32_codec import NAME, register


RATES = (.05, .10, .20)


@torch.no_grad()
def cache_training(data, indices, model, variant, device):
    examples = []
    for index in progress(indices, f"Cache {variant}"):
        sample = data[index]
        x = sample["video"].unsqueeze(0)
        valid = sample["valid_mask"].unsqueeze(0)
        features, _ = encode_levels(model, x.to(device), variant)
        examples.append((x, valid, features.cpu()))
    return examples


def save_recovery(path, model, variant, stage1_hash, epoch):
    temporary = path.with_suffix(".tmp")
    torch.save({"format": "packed_6bit_branch_recovery_v1", "variant": variant,
                "stage1_sha256": stage1_hash, "recovery": model.state_dict(), "epoch": epoch}, temporary)
    temporary.replace(path)


def train_recovery(args, runner, network, model, variant, examples, selection, directory, stage1_hash):
    optimizer = torch.optim.Adam(network.parameters(), lr=args.lr)
    _, _, slots = packet_layout()
    validation_args = SimpleNamespace(device=args.device, seed=args.seed + 10000, loss_rates=RATES)
    best = math.inf
    history = []
    for epoch in range(args.epochs + 1):
        losses = []
        if epoch:
            network.train()
            rng = np.random.default_rng([args.seed, epoch])
            for index in progress(rng.permutation(len(examples)), f"{variant} epoch {epoch}"):
                x, valid, clean = (item.to(args.device) for item in examples[index])
                rate = float(rng.choice(RATES))
                patterns = tuple(packet_cases(args.seed + epoch, int(index), (rate,)))
                _, _, lost = patterns[int(rng.integers(1, 3))]
                missing = torch.from_numpy(lost[slots]).to(args.device)
                received = clean.masked_fill(missing, 0)
                prediction = network(received, missing)
                rgb = decode_video(model, prediction, variant)
                mask = valid.expand_as(x)
                rgb_mse = (rgb - x).square().masked_fill(~mask, 0).sum() / mask.sum()
                latent_mse = (prediction - clean).square().masked_select(missing).mean()
                loss = rgb_mse + args.feature_weight * latent_mse
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Invalid loss for {variant}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.item())
            save_recovery(directory / "last.pt", network, variant, stage1_hash, epoch)
        network.eval()
        validation = evaluate(selection, {variant: model}, runner.psnr, validation_args,
                              recoveries={variant: network}, label=f"Selection {variant} epoch {epoch}")
        metrics = summarize(validation, runner.psnr)
        if epoch == 0 and any(row["sse"] != row["recovered_sse"] for row in validation):
            raise RuntimeError("Initial receiver did not reproduce zero-fill")
        nonzero = [row for row in metrics if row["nominal_loss"] > 0]
        score = sum(row["recovered_mse"] for row in nonzero) / len(nonzero)
        if score < best:
            best = score
            save_recovery(directory / "best.pt", network, variant, stage1_hash, epoch)
        history.append({"epoch": epoch, "updates": epoch * len(examples),
                        "train_loss": sum(losses) / len(losses) if losses else None,
                        "selection_mse": score, "validation": metrics})
        runner.write_json(directory / "history.json", history)
        print(f"{variant} epoch {epoch}: mean-loss PSNR {runner.psnr(score):.3f} dB", flush=True)
    return torch.load(directory / "best.pt", map_location="cpu", weights_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spatial-checkpoint", type=Path, required=True)
    parser.add_argument("--common-checkpoint", type=Path, required=True)
    parser.add_argument("--train-subset", type=Path, action="append", required=True)
    parser.add_argument("--selection-subset", type=Path, required=True)
    parser.add_argument("--reds-archive", type=Path, required=True)
    parser.add_argument("--train-gops", type=int, default=96)
    parser.add_argument("--eval-gops-per-sequence", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--feature-weight", type=float, default=.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "mstvsclike_common32_6bit_recovery")
    args = parser.parse_args()
    if min(args.train_gops, args.epochs) < 1 or not 1 <= args.eval_gops_per_sequence <= 25 or args.seed < 0:
        parser.error("Invalid GOP counts, epoch count or seed")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.feature_weight) or args.feature_weight < 0:
        parser.error("Invalid learning rate or feature weight")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    sys.path[:0] = [str(HERE.parent), str(PROJECT / "tools"), str(PROJECT / "step")]
    runner = importlib.import_module("stage1_codec")
    codec = importlib.import_module("40_residual_full_codec")
    dataset_type = importlib.import_module("46_reds_multivideo_ablation").DeterministicCropDataset
    recovery_type = importlib.import_module("10_branch_recovery").PackedBranchRecovery
    register(runner)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    paths = {NAME: args.spatial_checkpoint, runner.COMMON32_VARIANT: args.common_checkpoint}
    models = {}
    stage1 = {}
    for variant, checkpoint in paths.items():
        model, resolved = load_codec(runner, codec, checkpoint, variant, args.device)
        models[variant] = model
        stage1[variant] = {"path": str(resolved), "sha256": runner.digest(resolved)}

    datasets = []
    try:
        for path in args.train_subset:
            datasets.append(open_subset(dataset_type, path / "sharp_subset.zip", path / "manifest.json", "train", full_frame=True))
        train = TrainingMix(datasets)
        path = args.selection_subset
        selection = open_subset(dataset_type, path / "sharp_subset.zip", path / "manifest.json", "val", full_frame=True)
        datasets.append(selection)
        test = open_full_archive(dataset_type, args.reds_archive, "val", full_frame=True, gops_per_sequence=args.eval_gops_per_sequence)
        datasets.append(test)
        excluded = set(selection.sequence_names)
        test.rows = [row for row in test.rows if row["sequence"] not in excluded]
        test.sequence_names = sorted({row["sequence"] for row in test.rows})
        test.manifest_sha256 = hashlib.sha256(json.dumps(test.rows, sort_keys=True).encode()).hexdigest()
        if not len(test):
            raise ValueError("The selection subset must leave some official validation sequences for testing")

        indices = np.linspace(0, len(train) - 1, min(args.train_gops, len(train)), dtype=int).tolist()
        out = output_directory(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True, exist_ok=False)
        print(f"Output {out}", flush=True)
        config = {"stage1": stage1, "train": train.description(), "train_gop_indices": indices,
                  "selection": selection.description(), "test": test.description(), "excluded_test_sequences": sorted(excluded),
                  "recovery": "same 2D/3D split for both codecs; the first feature slot uses 2D and the remaining three use 3D",
                  "packet_payload_bytes": PACKET_PAYLOAD_BYTES, "packets_per_gop": PACKET_COUNT,
                  "interleave_seed": INTERLEAVE_SEED, "seed": args.seed, "loss_rates": RATES,
                  "epochs": args.epochs, "lr": args.lr, "feature_weight": args.feature_weight}
        runner.write_json(out / "config.json", config)
        recoveries = {}
        best_epochs = {}
        for variant, model in models.items():
            torch.manual_seed(args.seed)
            network = recovery_type().to(args.device)
            directory = out / variant
            directory.mkdir()
            examples = cache_training(train, indices, model, variant, args.device)
            best = train_recovery(args, runner, network, model, variant, examples, selection, directory, stage1[variant]["sha256"])
            del examples
            network.load_state_dict(best["recovery"], strict=True)
            recoveries[variant] = network.eval()
            best_epochs[variant] = best["epoch"]

        test_args = SimpleNamespace(device=args.device, seed=args.seed + 20000, loss_rates=RATES)
        rows = evaluate(test, models, runner.psnr, test_args, recoveries=recoveries, label="Held-out 6-bit packet erasures")
        with (out / "per_gop.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        summary = summarize(rows, runner.psnr)
        runner.write_json(out / "comparison.json", {"test_seed": test_args.seed, "best_epochs": best_epochs, "results": summary})
        for row in summary:
            print(f"{row['variant']} {row['loss_pattern']} {row['nominal_loss']:.0%}: "
                  f"{row['psnr_db']:.3f} -> {row['recovered_psnr_db']:.3f} dB", flush=True)
    finally:
        for dataset in datasets:
            dataset.close()


if __name__ == "__main__":
    main()
