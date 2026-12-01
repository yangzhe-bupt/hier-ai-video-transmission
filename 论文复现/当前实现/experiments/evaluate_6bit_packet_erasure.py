"""Compare two 6-bit Stage I codecs on matched packet erasures offline."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime
import importlib
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from evaluate_spatial32_clean import progress
from experiment_paths import HERE, OUTPUTS, PROJECT, checkpoint_path, output_directory
from run_step58_subset import open_full_archive
from spatial32_6bit_stream import BITS, PAYLOAD_BYTES, SHAPE, codes_from_levels, decode_levels, pack_codes, unpack_codes
from spatial32_codec import NAME, register


PACKET_PAYLOAD_BYTES = 1152
SYMBOLS_PER_PACKET = PACKET_PAYLOAD_BYTES * 8 // BITS
PACKET_COUNT = math.ceil(PAYLOAD_BYTES / PACKET_PAYLOAD_BYTES)
INTERLEAVE_SEED = 20261129


def load_codec(runner, codec, path, variant, device):
    path = checkpoint_path(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved.get("format") != "individual_bottleneck_v1" or saved.get("variant") != variant
            or runner.checkpoint_precision(saved) != BITS):
        raise ValueError(f"Expected a {BITS}-bit checkpoint for {variant}: {path}")
    model = runner.build_model(codec, variant)
    runner.configure_precision(model, BITS)
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval().requires_grad_(False)
    return model, path


def encode_levels(model, video, variant):
    if variant == NAME:
        levels = model.quantizer(model.to_latent(model.spatial_encoder(video.flatten(0, 1))))
        quantizer = model.quantizer
    else:
        common, individual, _ = model.encode_features(video)
        levels = torch.cat((common, individual), dim=1).squeeze(0)
        quantizer = model.common_quantizer
        detail = model.individual_quantizer
        if (detail.min_value, detail.max_value) != (quantizer.min_value, quantizer.max_value):
            raise ValueError("Common and residual branches must use the same quantizer bounds")
    if tuple(levels.shape) != SHAPE:
        raise ValueError(f"Unexpected {variant} feature shape {tuple(levels.shape)}")
    return levels, (quantizer.min_value, quantizer.max_value)


def decode_video(model, levels, variant):
    if variant == NAME:
        return model.spatial_decoder(model.from_latent(levels)).unsqueeze(0)
    return model.decode_features(levels[:1].unsqueeze(0), levels[1:].unsqueeze(0))[0]


def packet_layout():
    order = torch.randperm(math.prod(SHAPE), generator=torch.Generator().manual_seed(INTERLEAVE_SEED))
    inverse = order.argsort()
    slots = (inverse // SYMBOLS_PER_PACKET).numpy().reshape(SHAPE)
    return order, inverse, slots


def packet_cases(seed, index, rates):
    yield "complete", 0.0, np.zeros(PACKET_COUNT, dtype=bool)
    rng = np.random.default_rng([seed, index])
    ranked = rng.permutation(PACKET_COUNT)
    start = rng.integers(PACKET_COUNT)
    distance = (np.arange(PACKET_COUNT) - start) % PACKET_COUNT
    for rate in rates:
        lost_count = int(round(rate * PACKET_COUNT))
        random = np.zeros(PACKET_COUNT, dtype=bool)
        random[ranked[:lost_count]] = True
        yield "random", rate, random
        yield "burst", rate, distance < lost_count


def reconstruct_payload(payload, lost, inverse, missing, bounds, device):
    if lost.any():
        received = bytearray(payload)
        for index in np.flatnonzero(lost):
            first = int(index) * PACKET_PAYLOAD_BYTES
            last = min(first + PACKET_PAYLOAD_BYTES, len(payload))
            received[first:last] = bytes(last - first)
    else:
        received = payload
    return unpack_received(received, inverse, missing, bounds, device)


def unpack_received(payload, inverse, missing, bounds, device):
    codes = unpack_codes(payload).flatten()[inverse].reshape(SHAPE)
    levels = decode_levels(codes, bounds, device)
    return levels.masked_fill(missing, 0)


@torch.inference_mode()
def evaluate(data, models, psnr, args, *, recoveries=None, label="6-bit packet erasures"):
    order, inverse, slots = packet_layout()
    rows = []
    for index, sample in enumerate(progress(data, label)):
        video = sample["video"].unsqueeze(0).to(args.device)
        valid_pixels = sample["valid_mask"].unsqueeze(0).to(args.device).expand_as(video)
        pixels = int(valid_pixels.sum().item())
        streams = {}
        for variant, model in models.items():
            levels, bounds = encode_levels(model, video, variant)
            codes = codes_from_levels(levels, bounds).cpu().flatten()[order].reshape(SHAPE)
            payload = pack_codes(codes)
            if len(payload) != PAYLOAD_BYTES:
                raise RuntimeError("Feature payload size changed")
            streams[variant] = (payload, levels, bounds)
        for kind, rate, lost in packet_cases(args.seed, index, args.loss_rates):
            missing = torch.from_numpy(lost[slots]).to(args.device)
            lost_packets = int(lost.sum())
            lost_symbols = int(missing.sum().item())
            for variant, model in models.items():
                payload, clean, bounds = streams[variant]
                received = reconstruct_payload(payload, lost, inverse, missing, bounds, args.device)
                if kind == "complete" and not torch.equal(received, clean):
                    raise RuntimeError(f"Lossless packet round trip changed features for {variant}")
                recovered = decode_video(model, received, variant)
                sse = (recovered - video).square().masked_fill(~valid_pixels, 0).sum(dtype=torch.float64).item()
                if not math.isfinite(sse):
                    raise RuntimeError(f"Invalid reconstruction error for {variant} on {sample['sequence']}")
                row = {"sequence": sample["sequence"], "start_frame": int(sample["start"]), "variant": variant,
                       "loss_pattern": kind, "nominal_loss": rate, "packets": PACKET_COUNT,
                       "lost_packets": lost_packets, "lost_symbols": lost_symbols, "pixels": pixels,
                       "sse": sse, "psnr_db": psnr(sse / pixels)}
                if recoveries is not None:
                    repaired = recoveries[variant](received, missing)
                    if not torch.equal(repaired[~missing], received[~missing]):
                        raise RuntimeError(f"Recovery changed received symbols for {variant}")
                    if kind == "complete":
                        recovered_sse = sse
                    else:
                        frames = decode_video(model, repaired, variant)
                        recovered_sse = (frames - video).square().masked_fill(~valid_pixels, 0).sum(dtype=torch.float64).item()
                    if not math.isfinite(recovered_sse):
                        raise RuntimeError(f"Invalid recovery error for {variant} on {sample['sequence']}")
                    row.update(recovered_sse=recovered_sse, recovered_psnr_db=psnr(recovered_sse / pixels))
                rows.append(row)
    return rows


def summarize(rows, psnr):
    groups = defaultdict(list)
    for row in rows:
        groups[row["loss_pattern"], row["nominal_loss"], row["variant"]].append(row)
    output = []
    for (pattern, rate, variant), group in groups.items():
        pixels = sum(row["pixels"] for row in group)
        mse = sum(row["sse"] for row in group) / pixels
        result = {"variant": variant, "loss_pattern": pattern, "nominal_loss": rate,
                  "actual_packet_loss": sum(row["lost_packets"] for row in group) / (len(group) * PACKET_COUNT),
                  "gops": len(group), "psnr_db": psnr(mse),
                  "p05_gop_psnr_db": float(np.percentile([row["psnr_db"] for row in group], 5))}
        if "recovered_sse" in group[0]:
            recovered_mse = sum(row["recovered_sse"] for row in group) / pixels
            result.update(recovered_mse=recovered_mse, recovered_psnr_db=psnr(recovered_mse),
                          gain_db=psnr(recovered_mse) - result["psnr_db"],
                          recovered_p05_gop_psnr_db=float(np.percentile([row["recovered_psnr_db"] for row in group], 5)))
        output.append(result)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spatial-checkpoint", type=Path, required=True)
    parser.add_argument("--common-checkpoint", type=Path, required=True)
    parser.add_argument("--reds-archive", type=Path, required=True)
    parser.add_argument("--gops-per-sequence", type=int, default=3)
    parser.add_argument("--loss-rates", type=float, nargs="+", default=[.05, .10, .20])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "mstvsclike_common32_6bit_erasure")
    args = parser.parse_args()
    if not 1 <= args.gops_per_sequence <= 25 or args.seed < 0:
        parser.error("Choose 1 to 25 GOPs per sequence and a nonnegative seed")
    if any(not 0 < rate <= 1 for rate in args.loss_rates):
        parser.error("Loss rates must be greater than zero and at most one")
    args.loss_rates = sorted(set(args.loss_rates))
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    sys.path[:0] = [str(HERE.parent), str(PROJECT / "tools"), str(PROJECT / "step")]
    runner = importlib.import_module("stage1_codec")
    codec = importlib.import_module("40_residual_full_codec")
    dataset_type = importlib.import_module("46_reds_multivideo_ablation").DeterministicCropDataset
    register(runner)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    spatial, spatial_path = load_codec(runner, codec, args.spatial_checkpoint, NAME, args.device)
    common, common_path = load_codec(runner, codec, args.common_checkpoint, runner.COMMON32_VARIANT, args.device)
    out = output_directory(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output {out}", flush=True)
    data = open_full_archive(dataset_type, args.reds_archive, "val", full_frame=True,
                             gops_per_sequence=args.gops_per_sequence)
    try:
        rows = evaluate(data, {NAME: spatial, runner.COMMON32_VARIANT: common}, runner.psnr, args)
    finally:
        data.close()
    with (out / "per_gop.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, runner.psnr)
    runner.write_json(out / "comparison.json", {
        "dataset": data.description(), "seed": args.seed, "interleave_seed": INTERLEAVE_SEED,
        "checkpoints": {NAME: str(spatial_path), runner.COMMON32_VARIANT: str(common_path)},
        "protocol": "packed 6-bit features; same erased packet IDs for both models; zeros in missing decoded levels",
        "payload_bytes_per_gop": PAYLOAD_BYTES, "packet_payload_bytes": PACKET_PAYLOAD_BYTES,
        "packets_per_gop": PACKET_COUNT, "results": summary,
    })
    for line in summary:
        print(f"{line['variant']} {line['loss_pattern']} {line['nominal_loss']:.0%}: "
              f"PSNR {line['psnr_db']:.4f} dB, P05 {line['p05_gop_psnr_db']:.4f} dB", flush=True)


if __name__ == "__main__":
    main()
