"""Train a receiver for the frozen 3-bit wide codec and verify it over localhost UDP."""

import argparse
from datetime import datetime
import importlib
import math
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import torch

from evaluate_spatial32_clean import masked_sse, progress
from experiment_paths import HERE, OUTPUTS, PROJECT, output_directory
from run_step58_subset import open_full_archive
from udp_3bit_wide_loopback import WIDE_CHECKPOINT, load_wide_codec
from udp_common32_burst_comparison import INTERLEAVE_SEED, RECOVERY_FORMAT, packet_cases, packet_layout


RATES = (.10, .20)


def decode(codec, features):
    return codec.decode_features(features[:1].unsqueeze(0), features[1:].unsqueeze(0))[0]


@torch.no_grad()
def cache_gops(dataset, indices, codec, device, label):
    examples = []
    for index in progress(indices, label):
        sample = dataset[index]
        video = sample["video"].unsqueeze(0)
        common, individual, _ = codec.encode_features(video.to(device))
        features = torch.cat((common, individual), dim=1)[0].cpu()
        examples.append((video.mul(255).round().byte(), sample["valid_mask"].unsqueeze(0), features))
    return examples


def unpack_sample(sample, device):
    video, mask, features = sample
    x = video.to(device, dtype=torch.float32).div_(255)
    return x, mask.to(device).expand_as(x), features.to(device)


def missing_features(clean, slots, lost):
    return torch.as_tensor(lost, dtype=torch.bool, device=clean.device)[slots].reshape_as(clean)


def train_epoch(args, receiver, codec, examples, slots, optimizer, epoch):
    receiver.train()
    rng = np.random.default_rng([args.seed, epoch])
    train_loss = 0.0
    for index in progress(rng.permutation(len(examples)), f"Receiver train {epoch}/{args.epochs}"):
        x, valid, clean = unpack_sample(examples[index], args.device)
        rate = float(rng.choice(RATES))
        cases = tuple(packet_cases(args.seed + epoch, int(index), (rate,)))
        missing = missing_features(clean, slots, cases[int(rng.integers(1, 3))][2])
        received = clean.masked_fill(missing, 0)
        repaired = receiver(received, missing)
        rgb_mse = masked_sse(decode(codec, repaired), x, valid) / valid.sum()
        feature_mse = (repaired - clean).square().masked_select(missing).mean()
        loss = rgb_mse + args.feature_weight * feature_mse
        if not torch.isfinite(loss):
            raise RuntimeError("Receiver training loss is non-finite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(receiver.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        train_loss += loss.item()
    return train_loss / len(examples)


@torch.no_grad()
def assess(receiver, codec, examples, slots, device, seed, psnr, label):
    receiver.eval()
    totals = {rate: {"pixels": 0, "zero_sse": 0.0, "recovered_sse": 0.0} for rate in (0.0, *RATES)}
    for index, sample in enumerate(progress(examples, label)):
        x, valid, clean = unpack_sample(sample, device)
        pixels = int(valid.sum().item())
        for pattern, rate, lost in packet_cases(seed, index, RATES):
            if pattern == "random":
                continue
            missing = missing_features(clean, slots, lost)
            received = clean.masked_fill(missing, 0)
            repaired = receiver(received, missing)
            if not torch.equal(repaired[~missing], received[~missing]):
                raise RuntimeError("Receiver changed a received feature")
            zero = masked_sse(decode(codec, received), x, valid).item()
            score = zero if rate == 0 else masked_sse(decode(codec, repaired), x, valid).item()
            if not math.isfinite(score):
                raise RuntimeError("Receiver produced a non-finite error")
            totals[rate]["pixels"] += pixels
            totals[rate]["zero_sse"] += zero
            totals[rate]["recovered_sse"] += score
    results = []
    for rate, row in totals.items():
        zero_db = psnr(row["zero_sse"] / row["pixels"])
        recovered_mse = row["recovered_sse"] / row["pixels"]
        results.append({"nominal_loss": rate, "gops": len(examples), "zero_fill_psnr_db": zero_db,
                        "recovered_psnr_db": psnr(recovered_mse), "gain_db": psnr(recovered_mse) - zero_db,
                        "recovered_mse": recovered_mse})
    return results


def save_receiver(path, receiver, stage1_sha256, epoch):
    temporary = path.with_suffix(".tmp")
    torch.save({"format": RECOVERY_FORMAT, "stage1_sha256": stage1_sha256, "interleave_seed": INTERLEAVE_SEED,
                "epoch": epoch, "recovery": receiver.state_dict()}, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=WIDE_CHECKPOINT)
    parser.add_argument("--reds-root", type=Path, default=Path(r"D:\Datasets\REDS"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--feature-weight", type=float, default=.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "mstvsclike_common32_wide_3bit_recovery")
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Expected positive epochs and learning rate, and a nonnegative seed")
    if not math.isfinite(args.feature_weight) or args.feature_weight < 0:
        parser.error("Feature weight must be finite and nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    sys.path[:0] = [str(PROJECT / "tools"), str(PROJECT / "step"), str(HERE)]
    runner = importlib.import_module("stage1_codec")
    codec_factory = importlib.import_module("40_residual_full_codec")
    dataset_type = importlib.import_module("46_reds_multivideo_ablation").DeterministicCropDataset
    recovery_type = importlib.import_module("10_branch_recovery").PackedBranchRecovery
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    codec, parent = load_wide_codec(runner, codec_factory, args.checkpoint, args.device)
    receiver = recovery_type(channels=64).to(args.device)
    optimizer = torch.optim.Adam(receiver.parameters(), lr=args.lr)
    _, _, slots = packet_layout(3, args.device)
    digest = runner.digest(parent)
    output = output_directory(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output {output}", flush=True)

    train = open_full_archive(dataset_type, args.reds_root / "train_sharp.zip", "train",
                              full_frame=True, gops_per_sequence=1)
    try:
        examples = cache_gops(train, range(len(train)), codec, args.device, "Cache REDS training")
    finally:
        train.close()
    validation = open_full_archive(dataset_type, args.reds_root / "val_sharp.zip", "val",
                                   full_frame=True, gops_per_sequence=3)
    selection_names = set(validation.sequence_names[::3])
    selection_indices = [i for i, row in enumerate(validation.rows) if row["sequence"] in selection_names]
    test_indices = [i for i, row in enumerate(validation.rows) if row["sequence"] not in selection_names]
    runner.write_json(output / "config.json", {"stage1": str(parent), "stage1_sha256": digest,
                      "train": train.description(), "selection_sequences": sorted(selection_names),
                      "test_sequences": sorted(set(validation.sequence_names) - selection_names),
                      "selection_gops": len(selection_indices), "test_gops": len(test_indices),
                      "rates": RATES, "seed": args.seed, "interleave_seed": INTERLEAVE_SEED,
                      "epochs": args.epochs, "lr": args.lr, "feature_weight": args.feature_weight})
    try:
        selection = cache_gops(validation, selection_indices, codec, args.device, "Cache receiver selection")
        test = cache_gops(validation, test_indices, codec, args.device, "Cache receiver holdout")
    finally:
        validation.close()

    history = []
    best = math.inf
    best_path = output / "best.pt"
    for epoch in range(args.epochs + 1):
        loss = train_epoch(args, receiver, codec, examples, slots, optimizer, epoch) if epoch else None
        scores = assess(receiver, codec, selection, slots, args.device, args.seed + 10000, runner.psnr,
                        f"Selection epoch {epoch}")
        if epoch == 0 and any(row["gain_db"] != 0 for row in scores):
            raise RuntimeError("The initialized receiver must match zero fill")
        criterion = sum(row["recovered_mse"] for row in scores[1:]) / len(RATES)
        if criterion < best:
            best = criterion
            save_receiver(best_path, receiver, digest, epoch)
        if epoch:
            save_receiver(output / "last.pt", receiver, digest, epoch)
        history.append({"epoch": epoch, "train_loss": loss, "selection": scores})
        runner.write_json(output / "history.json", history)
        print(f"Receiver epoch {epoch}/{args.epochs}: " + ", ".join(
            f"{row['nominal_loss']:.0%} {row['zero_fill_psnr_db']:.3f} -> {row['recovered_psnr_db']:.3f} dB"
            for row in scores[1:]), flush=True)

    state = torch.load(best_path, map_location="cpu", weights_only=True)
    receiver.load_state_dict(state["recovery"], strict=True)
    heldout = assess(receiver, codec, test, slots, args.device, args.seed + 20000, runner.psnr, "Receiver holdout")
    runner.write_json(output / "comparison.json", {"best_epoch": state["epoch"], "results": heldout})
    del receiver, codec, optimizer
    if args.device == "cuda":
        torch.cuda.empty_cache()
    subprocess.run([sys.executable, "-B", str(HERE / "udp_common32_burst_comparison.py"),
                    "--checkpoint", str(parent), "--recovery-checkpoint", str(best_path),
                    "--device", args.device, "--output-root", str(output / "udp")], check=True)
    print(f"Receiver training and UDP comparison complete: {output}", flush=True)


if __name__ == "__main__":
    main()
