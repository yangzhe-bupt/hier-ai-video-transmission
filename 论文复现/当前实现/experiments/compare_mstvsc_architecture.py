"""Compare spatial and MSTVSC-style Stage I codecs at a matched feature payload."""

import argparse
from datetime import datetime
import importlib
import math
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from experiment_paths import HERE, OUTPUTS, PROJECT, checkpoint_path, output_directory
from run_step58_subset import TrainingMix, open_subset
from spatial32_codec import CHANNELS, NAME, Spatial32Codec


SPATIAL = "spatial32c32"
ALIGNED = "mstvsclike_grid16"
COMMON32 = "mstvsclike_common32"


def build_model(runner, codec, variant, saved, bits, seed, preserve_spatial_init=False):
    torch.manual_seed(seed)
    if variant == SPATIAL:
        model = Spatial32Codec(codec.factory(runner.BASE_MODEL), CHANNELS)
    else:
        model = runner.build_model(codec, variant)
    runner.configure_precision(model, bits)
    layers = ("spatial_encoder", "spatial_decoder")
    if preserve_spatial_init:
        layers += ("to_latent", "from_latent")
    for name in layers:
        prefix = name + "."
        getattr(model, name).load_state_dict({key[len(prefix):]: value for key, value in saved["model"].items()
                                             if key.startswith(prefix)}, strict=True)
    return model


@torch.no_grad()
def check_model(model, variant, x, bits):
    model.eval()
    if variant == SPATIAL:
        features = (model.to_latent(model.spatial_encoder(x.flatten(0, 1))).unflatten(0, x.shape[:2]),)
        expected = [(4, 32, 32, 32)]
    elif variant == COMMON32:
        common, individual, _ = model.encode_features(x)
        features = (common, individual)
        expected = [(1, CHANNELS, 32, 32), (3, CHANNELS, 32, 32)]
    else:
        common, individual, _ = model.encode_features(x)
        features = (common, individual)
        aligned = importlib.import_module('mstvsc_aligned_codec')
        expected = [(1, aligned.COMMON_CHANNELS, 16, 16), (4, aligned.INDIVIDUAL_CHANNELS, 8, 8)]
    shapes = [tuple(feature.shape[1:]) for feature in features]
    count = sum(math.prod(shape) for shape in shapes)
    if shapes != expected or count != 131072:
        raise RuntimeError(f"Invalid transmitted feature shapes: {shapes}")
    reconstructed, aux, _ = model(x)
    if reconstructed.shape != x.shape or not torch.isfinite(reconstructed).all() or not torch.isfinite(aux):
        raise RuntimeError("Invalid reconstruction or auxiliary loss")
    return {"latent_shapes_without_batch": shapes, "features_per_gop": count,
            "feature_bytes_per_gop": count * bits // 8,
            "parameters": sum(parameter.numel() for parameter in model.parameters())}


@torch.no_grad()
def check_preserved_initialization(runner, codec, saved, args, x):
    reference = build_model(runner, codec, SPATIAL, saved, args.bits, args.seed, True).to(args.device).eval()
    candidate = build_model(runner, codec, COMMON32, saved, args.bits, args.seed, True).to(args.device).eval()
    base = reference.to_latent(reference.spatial_encoder(x.flatten(0, 1)))
    levels = reference.quantizer(base).unflatten(0, x.shape[:2])
    common, individual, _ = candidate.encode_features(x)
    torch.testing.assert_close(torch.cat((common, individual), dim=1), levels, rtol=0, atol=0)
    difference = (candidate(x)[0] - reference(x)[0]).abs().max().item()
    if difference > 1e-6:
        raise RuntimeError(f"Initial reconstruction differs from the reference by {difference:g}")
    print(f"Initial latent levels match exactly. Max pixel difference {difference:g}", flush=True)
    return {"quantized_levels_match": True, "maximum_pixel_difference": difference}


def quantization_diagnostic(runner, model, variant, batches, device):
    names = ("quantizer",) if variant == SPATIAL else ("common_quantizer", "individual_quantizer")
    originals = {name: getattr(model, name) for name in names}
    results = {}
    try:
        results["rounded"] = runner.evaluate(model, batches, device)[0]
        for name, quantizer in originals.items():
            setattr(model, name, nn.Hardtanh(quantizer.min_value, quantizer.max_value))
        results["clipped_float"] = runner.evaluate(model, batches, device)[0]
        for name in names:
            setattr(model, name, nn.Identity())
        results["unclipped_float"] = runner.evaluate(model, batches, device)[0]
    finally:
        for name, quantizer in originals.items():
            setattr(model, name, quantizer)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Source of the shared 2D spatial weights")
    parser.add_argument("--train-subset", type=Path, action="append", required=True)
    parser.add_argument("--evaluation-subset", type=Path, required=True)
    parser.add_argument("--variant", choices=(SPATIAL, ALIGNED, COMMON32), help="Train one codec; by default train both")
    parser.add_argument("--warm-start", type=Path, help="Resume model weights with a fresh Adam optimizer")
    parser.add_argument("--preserve-spatial-init", action="store_true",
                        help="Compare the full-grid temporal variant and spatial baseline from the same pretrained codec")
    parser.add_argument("--bits", choices=(3, 4, 6, 8), type=int, default=6)
    parser.add_argument("--train-gops", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--aux-weight", type=float, default=.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--check-only", action="store_true", help="Check both codecs and their latent shapes without training")
    parser.add_argument("--diagnose-quantization", action="store_true",
                        help="Compare rounded, clipped float and unclipped float validation PSNR")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "mstvsclike_payload_comparison")
    args = parser.parse_args()
    if min(args.train_gops, args.epochs, args.batch_size) < 1 or args.seed < 0:
        parser.error("Counts must be positive and the seed nonnegative")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.aux_weight) or args.aux_weight < 0:
        parser.error("Invalid learning rate or auxiliary weight")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.warm_start and not args.variant:
        parser.error("Specify --variant when providing --warm-start")
    if args.preserve_spatial_init and (args.warm_start or args.variant == ALIGNED):
        parser.error("Preserved spatial initialization is for spatial32c32 and mstvsclike_common32")
    default_pair = (SPATIAL, COMMON32 if args.preserve_spatial_init else ALIGNED)
    variants = (args.variant,) if args.variant else default_pair

    sys.path[:0] = [str(HERE.parent), str(PROJECT / "tools"), str(PROJECT / "step")]
    runner = importlib.import_module("stage1_codec")
    codec = importlib.import_module("40_residual_full_codec")
    dataset_type = importlib.import_module("46_reds_multivideo_ablation").DeterministicCropDataset
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    checkpoint = checkpoint_path(args.checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("format") != "individual_bottleneck_v1" or saved.get("variant") != NAME:
        parser.error(f"Expected the current {NAME} checkpoint")
    warm_path = checkpoint_path(args.warm_start) if args.warm_start else None
    warm = torch.load(warm_path, map_location="cpu", weights_only=True) if warm_path else None
    if warm and (warm.get("format") != "individual_bottleneck_v1" or warm.get("variant") != args.variant
                 or runner.checkpoint_precision(warm) != args.bits):
        parser.error("Warm-start checkpoint must match the variant and quantization bits")
    path = args.evaluation_subset
    validation = open_subset(dataset_type, path / "sharp_subset.zip", path / "manifest.json", "val", full_frame=True)
    train_sets = []
    try:
        sample = validation[0]["video"].unsqueeze(0).to(args.device)
        parity = check_preserved_initialization(runner, codec, saved, args, sample) if args.preserve_spatial_init else None
        if args.check_only:
            for variant in variants:
                model = build_model(runner, codec, variant, saved, args.bits, args.seed, args.preserve_spatial_init).to(args.device)
                if warm:
                    model.load_state_dict(warm["model"], strict=True)
                print(f"{variant} {check_model(model, variant, sample, args.bits)}", flush=True)
                del model
            return
        for path in args.train_subset:
            train_sets.append(open_subset(dataset_type, path / "sharp_subset.zip", path / "manifest.json", "train", full_frame=True))
        joined = TrainingMix(train_sets)
        indices = np.linspace(0, len(joined) - 1, min(args.train_gops, len(joined)), dtype=int).tolist()
        train = Subset(joined, indices)
        batches = DataLoader(validation, batch_size=args.batch_size, shuffle=False)
        out = output_directory(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True, exist_ok=False)
        config = {"shared_spatial_checkpoint": str(checkpoint), "checkpoint_sha256": runner.digest(checkpoint),
                  "initialization": "same pretrained 2D spatial encoder and decoder; new bottlenecks in both variants",
                  "train": joined.description(), "chosen_train_gop_indices": indices, "validation": validation.description(),
                  "bits": args.bits, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                  "aux_weight": args.aux_weight, "seed": args.seed, "packet_loss": 0,
                  "inference_refinement_steps": 0}
        if parity:
            config.update(initialization="same pretrained spatial codec, zero-initialized temporal corrections",
                          initial_reconstruction=parity)
        if warm_path:
            config.update(initialization="same-variant checkpoint; fresh Adam", warm_start=str(warm_path),
                          warm_start_sha256=runner.digest(warm_path), warm_start_epoch=warm["epoch"])
        runner.write_json(out / "config.json", config)
        print(f"Output {out}", flush=True)
        results = {}
        for variant in variants:
            model = build_model(runner, codec, variant, saved, args.bits, args.seed, args.preserve_spatial_init).to(args.device)
            if warm:
                model.load_state_dict(warm["model"], strict=True)
            shape_info = check_model(model, variant, sample, args.bits)
            directory = out / variant
            directory.mkdir()
            print(f"{variant} {shape_info}", flush=True)
            diagnostics = {}
            if args.diagnose_quantization:
                diagnostics["start"] = quantization_diagnostic(runner, model, variant, batches, args.device)
                runner.write_json(directory / "quantization.json", diagnostics)
            torch.manual_seed(args.seed)
            started = perf_counter()
            best = runner.train_one(args, model, train, batches, directory, variant, {**config, **shape_info})
            results[variant] = {**shape_info, **best, "training_and_validation_seconds": perf_counter() - started}
            runner.write_json(out / "comparison.json", results)
            if args.diagnose_quantization:
                best_state = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
                model.load_state_dict(best_state["model"], strict=True)
                diagnostics["best"] = quantization_diagnostic(runner, model, variant, batches, args.device)
                runner.write_json(directory / "quantization.json", diagnostics)
            del model
    finally:
        validation.close()
        for dataset in train_sets:
            dataset.close()


if __name__ == "__main__":
    main()
