"""Train a receiver-only recovery network for the interleaved spatial32c32 stream."""

import argparse
from datetime import datetime
import hashlib
import importlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch import nn

import bench_spatial32_packets as packet
from experiment_paths import OUTPUTS, checkpoint_path, output_directory
from run_step58_subset import HERE, PROJECT, TrainingMix, open_subset
from spatial32_codec import CHANNELS, NAME, register


SHAPE = (4, CHANNELS, 32, 32)
TRAIN_RATES = (0.05, 0.10, 0.15)
VAL_SEED = 101


class Recovery(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(CHANNELS * 2, 32, 3, padding=1), nn.GELU(),
            nn.Conv3d(32, 32, 3, padding=1), nn.GELU(),
            nn.Conv3d(32, CHANNELS, 3, padding=1),
        )
        # Epoch zero must behave exactly like the zero-fill reference.
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, received, missing):
        x = torch.cat((received, missing.to(received.dtype)), dim=1).transpose(0, 1).unsqueeze(0)
        prediction = self.layers(x).squeeze(0).transpose(0, 1).clamp(-1, 1)
        return torch.where(missing, prediction, received)


def packet_layout():
    count = int(np.prod(SHAPE))
    order = torch.randperm(count, generator=torch.Generator().manual_seed(20261129))
    inverse = order.argsort()
    slots = torch.arange(count).div(packet.SYMBOLS_PER_PACKET, rounding_mode="floor")
    return order, inverse, slots[inverse].numpy().reshape(SHAPE), int(slots[-1]) + 1


def missing_mask(draws, rate, slots, device):
    return torch.from_numpy((draws < rate)[slots]).to(device)


@torch.no_grad()
def encode(model, x):
    return model.quantizer(model.to_latent(model.spatial_encoder(x)))


def reconstruct(model, latent):
    return model.spatial_decoder(model.from_latent(latent))


@torch.inference_mode()
def check_round_trip(model, sample, layout, packing, device):
    order, inverse, slots, packet_count = layout
    x = sample["video"].to(device)
    latent = model.to_latent(model.spatial_encoder(x))
    q = model.quantizer
    codes = ((latent.clamp(q.min_value, q.max_value) - q.min_value) / q.step_size).round().byte()
    packets = packet.encode(0, codes.cpu().flatten()[order], packing.pack_3bit)
    assert len(packets) == packet_count
    draws = np.random.default_rng([42, 0, 0]).random(packet_count)
    for rate in (0.0, 0.10):
        sent = [value if draws[i] >= rate else None for i, value in enumerate(packets)]
        restored, valid = packet.decode(0, sent, codes.numel(), packing.unpack_3bit)
        received_mask = ~valid[inverse].reshape(SHAPE)
        expected = missing_mask(draws, rate, slots, "cpu")
        assert torch.equal(received_mask, expected)
        levels = restored[inverse].to(device, dtype=latent.dtype).reshape(SHAPE) * q.step_size + q.min_value
        available = ~expected.to(device)
        torch.testing.assert_close(levels[available], q(latent)[available], rtol=0, atol=0)


@torch.inference_mode()
def evaluate(model, recovery, dataset, layout, device, seeds, subset_index, rates, limit=None, *, burst=False):
    recovery.eval()
    slots, packet_count = layout[2:]
    rows = []
    for index in range(min(len(dataset), limit) if limit else len(dataset)):
        item = dataset[index]
        x = item["video"].to(device)
        clean = encode(model, x)
        for seed in seeds:
            draws = np.random.default_rng([seed, subset_index, index]).random(packet_count)
            if burst:
                start = np.random.default_rng([seed, subset_index, index, 1]).integers(packet_count)
                distances = (np.arange(packet_count) - start) % packet_count
            for rate in rates:
                lost = draws < rate
                lost_count = int(lost.sum())
                if burst:
                    lost = distances < lost_count
                mask = torch.from_numpy(lost[slots]).to(device)
                received = clean.masked_fill(mask, 0)
                recovered = recovery(received, mask)
                if not torch.equal(recovered[~mask], clean[~mask]):
                    raise RuntimeError("Recovery changed received symbols")
                if rate == 0.0 and not torch.equal(recovered, clean):
                    raise RuntimeError("Recovery changed the zero-loss path")
                baseline_sse = (reconstruct(model, received) - x).square().sum(dtype=torch.float64).item()
                recovered_sse = (reconstruct(model, recovered) - x).square().sum(dtype=torch.float64).item()
                rows.append({"sequence": item["sequence"], "start": item["start"], "seed": seed,
                             "rate": rate, "lost_packets": lost_count, "packets": packet_count,
                             "pixels": x.numel(), "zero_fill_sse": baseline_sse, "recovery_sse": recovered_sse})
    return rows


def summarize(rows, psnr):
    result = []
    for rate in sorted({row["rate"] for row in rows}):
        group = [row for row in rows if row["rate"] == rate]
        pixels = sum(row["pixels"] for row in group)
        zero = sum(row["zero_fill_sse"] for row in group) / pixels
        recovered = sum(row["recovery_sse"] for row in group) / pixels
        result.append({
            "nominal_loss_rate": rate,
            "actual_loss_rate": sum(row["lost_packets"] for row in group) / sum(row["packets"] for row in group),
            "gop_trials": len(group), "zero_fill_psnr_db": psnr(zero), "recovery_psnr_db": psnr(recovered),
            "gain_db": psnr(recovered) - psnr(zero), "recovery_mse": recovered,
            "zero_fill_ge_27": sum(psnr(row["zero_fill_sse"] / row["pixels"]) >= 27 for row in group),
            "recovery_ge_27": sum(psnr(row["recovery_sse"] / row["pixels"]) >= 27 for row in group),
        })
    return result


def save_weights(path, recovery, epoch):
    temp = path.with_suffix(".tmp")
    torch.save({"recovery": recovery.state_dict(), "epoch": epoch}, temp)
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage1-checkpoint", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-root", type=Path, default=OUTPUTS / "spatial32_recovery")
    p.add_argument("--smoke", action="store_true", help="Train and test on one GOP per split")
    args = p.parse_args()
    if args.epochs < 1 or args.seed < 0:
        p.error("epochs must be positive and seed nonnegative")
    sys.path[:0] = [str(PROJECT / "tools"), str(PROJECT / "step")]
    runner = importlib.import_module("stage1_codec")
    codec = importlib.import_module("40_residual_full_codec")
    packing = importlib.import_module("35_quantization_methods")
    dataset_type = importlib.import_module("46_reds_multivideo_ablation").DeterministicCropDataset
    register(runner)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    args.stage1_checkpoint = checkpoint_path(args.stage1_checkpoint)
    stage1_sha256 = hashlib.sha256(args.stage1_checkpoint.read_bytes()).hexdigest()
    saved = torch.load(args.stage1_checkpoint, map_location="cpu", weights_only=True)
    if saved.get("variant") != NAME:
        raise ValueError(f"Expected the {NAME} Stage I checkpoint")
    model = runner.build_model(codec, NAME)
    model.load_state_dict(saved["model"], strict=True)
    model.to(args.device).eval().requires_grad_(False)
    recovery = Recovery().to(args.device)
    optimizer = torch.optim.Adam(recovery.parameters(), lr=1e-4)
    layout = packet_layout()
    parts = [open_subset(dataset_type, path / "sharp_subset.zip", path / "manifest.json", "train")
             for path in (HERE / "train_24x8", HERE / "train_12x8")]
    train = TrainingMix(parts)
    for i, dataset in enumerate(parts):
        dataset.crop_seed = args.seed + 100_003 * i
    val = open_subset(dataset_type, HERE / "val_sharp_subset.zip", HERE / "subset_manifest.json", "val")
    check_round_trip(model, val[0], layout, packing, args.device)
    out = output_directory(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    runner.write_json(out / "config.json", {
        "stage1_checkpoint": str(args.stage1_checkpoint.resolve()), "stage1_sha256": stage1_sha256,
        "epochs": args.epochs, "smoke": args.smoke, "device": args.device, "train_seed": args.seed,
        "validation_seed": VAL_SEED, "train_rates": TRAIN_RATES, "lr": 1e-4,
        "train_data": train.description(), "validation_data": val.description(),
        "payload_bytes_3bit_per_gop": runner.budget(NAME)["payload_bytes_3bit_per_gop"],
        "symbols_per_packet": packet.SYMBOLS_PER_PACKET, "interleaving_seed": 20261129,
        "loss": "RGB reconstruction MSE under IID packet erasure",
    })
    print(f"Output {out.resolve()}", flush=True)
    history = []
    best = float("inf")
    limit = 1 if args.smoke else None
    for epoch in range(args.epochs + 1):
        if epoch:
            recovery.train()
            train.current_epoch = epoch
            rng = np.random.default_rng([args.seed, epoch])
            epoch_order = rng.permutation(len(train))
            for index in epoch_order[:limit]:
                x = train[int(index)]["video"].to(args.device)
                clean = encode(model, x)
                rate = rng.choice(TRAIN_RATES)
                mask = missing_mask(rng.random(layout[3]), rate, layout[2], args.device)
                pred = recovery(clean.masked_fill(mask, 0), mask)
                loss = (reconstruct(model, pred) - x).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(recovery.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            save_weights(out / "last.pt", recovery, epoch)
        validation_rows = evaluate(model, recovery, val, layout, args.device, (VAL_SEED,), 0, packet.RATES, limit)
        validation = summarize(validation_rows, runner.psnr)
        score = sum(row["recovery_mse"] for row in validation) / len(validation)
        if score < best:
            best = score
            save_weights(out / "best.pt", recovery, epoch)
        history.append({"epoch": epoch, "selection_mse": score, "validation": validation})
        runner.write_json(out / "history.json", history)
        print("epoch=" + str(epoch) + " " + " ".join(
            f"{row['nominal_loss_rate']:.0%}: {row['zero_fill_psnr_db']:.2f} -> {row['recovery_psnr_db']:.2f} dB"
            for row in validation), flush=True)
    for dataset in [*parts, val]:
        dataset.close()

    result = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    recovery.load_state_dict(result["recovery"], strict=True)
    evaluations = []
    for index, subset in enumerate(("test_12x2", "test_6x4")):
        path = HERE / subset
        data = open_subset(dataset_type, path / "sharp_subset.zip", path / "manifest.json", "val")
        seeds = (42,) if args.smoke else (42, 43, 44)
        rows = evaluate(model, recovery, data, layout, args.device, seeds, index, (0.0, *packet.RATES), limit)
        summary = summarize(rows, runner.psnr)
        evaluations.append({"subset": subset, "seeds": seeds, "results": summary})
        runner.write_json(out / f"{subset}_per_gop.json", rows)
        data.close()
    assert hashlib.sha256(args.stage1_checkpoint.read_bytes()).hexdigest() == stage1_sha256
    result = {"best_epoch": result["epoch"], "stage1_checkpoint_unchanged": True,
              "smoke": args.smoke, "evaluations": evaluations}
    runner.write_json(out / "comparison.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
