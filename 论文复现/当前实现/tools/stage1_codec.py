"""Train and evaluate Stage I video codecs and their feature bottlenecks."""

import argparse
import csv
from datetime import datetime
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


BASE_MODEL = "residual_branches_moe_3bit"
ALIGNED_VARIANT = "mstvsclike_grid16"
COMMON32_VARIANT = "mstvsclike_common32"
COMMON32_DETAIL_VARIANT = "mstvsclike_common32_detail"
COMMON32_WIDE_VARIANT = "mstvsclike_common32_wide_detail"
COMMON32_DETAIL_VARIANTS = (COMMON32_DETAIL_VARIANT, COMMON32_WIDE_VARIANT)
COMMON32_VARIANTS = (COMMON32_VARIANT, *COMMON32_DETAIL_VARIANTS)
VARIANTS = {
    "baseline": (144, 4),
    "spatial36": (36, 8),
    "spatial48": (48, 8),
}
INDIVIDUAL_PREFIXES = ("individual_extractor.", "individual_upsample.")


class FrameProjection(nn.Module):
    """Apply a channel projection to each frame without changing its spatial grid."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.projection = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, features):
        return self.projection(features.flatten(0, 1)).unflatten(0, features.shape[:2])


class ProjectedIndividualBranch(nn.Module):
    def __init__(self, base, channels, *, sender):
        super().__init__()
        self.sender = sender
        self.project = FrameProjection(120, channels) if sender else FrameProjection(channels, 120)
        self.block = base.step07.SwinBlock3D(
            dim=channels, num_heads=3, window_size=(4, 4, 4), shift_size=(0, 0, 0)
        )
        base.step11.replace_mlp_with_moe(self.block, num_experts=4, top_k=2)

    def forward(self, x, return_aux=False):
        if self.sender:
            x = self.project(x)
        if return_aux:
            x, aux = self.block(x, return_aux=True)
            return (x if self.sender else self.project(x)), aux
        x = self.block(x)
        return x if self.sender else self.project(x)


def build_model(codec, variant):
    model = codec.factory(BASE_MODEL)
    if variant == ALIGNED_VARIANT:
        aligned = importlib.import_module("mstvsc_aligned_codec")
        return aligned.AlignedCodec(model, codec.study.base, FrameProjection, bits=6)
    if variant in COMMON32_VARIANTS:
        common_codec = importlib.import_module("mstvsc_common_codec")
        codec_types = {COMMON32_VARIANT: common_codec.Common32Codec,
                       COMMON32_DETAIL_VARIANT: common_codec.Common32DetailCodec,
                       COMMON32_WIDE_VARIANT: common_codec.Common32WideDetailCodec}
        return codec_types[variant](model, codec.study.base, bits=6)
    if variant != "baseline":
        channels, _ = VARIANTS[variant]
        model.individual_extractor = ProjectedIndividualBranch(codec.study.base, channels, sender=True)
        model.individual_upsample = ProjectedIndividualBranch(codec.study.base, channels, sender=False)
    return model


def common32_payload_channels(variant):
    common_codec = importlib.import_module("mstvsc_common_codec")
    return common_codec.CHANNELS * (2 if variant == COMMON32_WIDE_VARIANT else 1)


def budget(variant):
    if variant == ALIGNED_VARIANT:
        aligned = importlib.import_module("mstvsc_aligned_codec")
        common = aligned.COMMON_CHANNELS * 16**2
        individual = 4 * aligned.INDIVIDUAL_CHANNELS * 8**2
    elif variant in COMMON32_VARIANTS:
        common = common32_payload_channels(variant) * 32**2
        individual = 3 * common
    else:
        channels, side = VARIANTS[variant]
        individual = 4 * channels * side**2
        common = 120 * 8**2
    return {
        "common_elements": common,
        "individual_elements": individual,
        "payload_bytes_3bit_per_gop": (common + individual) * 3 // 8,
        "cbr_dimension_ratio_256_canvas": (common + individual) / (4 * 3 * 256**2),
    }


def model_precision(model):
    return (model.common_quantizer if hasattr(model, "common_quantizer") else model.quantizer).bits


def quantizer_names(model):
    if not hasattr(model, "common_quantizer"):
        return ("quantizer",)
    branches = ("common_quantizer", "individual_quantizer")
    return (*branches, "detail_quantizer") if hasattr(model, "detail_quantizer") else branches


def configure_precision(model, bits, *, detail_bits=None):
    if bits is None and detail_bits is None:
        return
    names = quantizer_names(model)
    if detail_bits is not None and "detail_quantizer" not in names:
        raise ValueError("只有宽特征版支持单独设置细节位宽")
    if bits is None:
        bits = model_precision(model)
    for name in names:
        quantizer = getattr(model, name)
        precision = detail_bits if name == "detail_quantizer" and detail_bits is not None else bits
        if quantizer.bits != precision:
            replacement = type(quantizer)(bits=precision, min_value=quantizer.min_value,
                                          max_value=quantizer.max_value)
            setattr(model, name, replacement.train(quantizer.training))


def feature_budget(variant, bits, *, detail_bits=None):
    values = budget(variant)
    elements = values["common_elements"] + values["individual_elements"]
    if detail_bits is not None:
        if variant != COMMON32_WIDE_VARIANT:
            raise ValueError("只有宽特征版可单独计算细节位宽")
        return {**values, "quantization_bits": bits if bits == detail_bits else None,
                "main_quantization_bits": bits, "detail_quantization_bits": detail_bits,
                "feature_bytes_per_gop": (elements // 2 * (bits + detail_bits) + 7) // 8}
    return {**values, "quantization_bits": bits, "feature_bytes_per_gop": (elements * bits + 7) // 8}


def checkpoint_precision(saved):
    bits = saved.get("quantization_bits", saved.get("data", {}).get("bits"))
    if bits is None:
        bits = 6 if saved.get("variant") in (ALIGNED_VARIANT, *COMMON32_VARIANTS) else 3
    if bits not in (3, 4, 6, 8):
        raise ValueError(f"不支持的检查点特征位宽 {bits}")
    return bits


def initialize_trunk(model, checkpoint):
    if checkpoint["config"]["model_variant"] != BASE_MODEL:
        raise ValueError("初始化源必须是可信的 Step40/Step56 原始 3-bit 分支权重")
    if hasattr(model, "common_projection") or hasattr(model, "common_delta"):
        for name in ("spatial_encoder", "spatial_decoder"):
            prefix = name + "."
            shared = {key[len(prefix):]: value for key, value in checkpoint["model"].items() if key.startswith(prefix)}
            getattr(model, name).load_state_dict(shared, strict=True)
        return
    shared = {
        key: value for key, value in checkpoint["model"].items()
        if not key.startswith(INDIVIDUAL_PREFIXES)
    }
    incompatible = model.load_state_dict(shared, strict=False)
    expected = {key for key in model.state_dict() if key.startswith(INDIVIDUAL_PREFIXES)}
    if set(incompatible.missing_keys) != expected or incompatible.unexpected_keys:
        raise RuntimeError("共享主干结构不匹配")


def load_warm_start(model, checkpoint, variant):
    state = checkpoint["model"]
    if checkpoint["variant"] == COMMON32_VARIANT and variant in COMMON32_DETAIL_VARIANTS:
        modules = ("detail_encoder", "detail_decoder")
        expected = {f"{name}.{key}" for name in modules for key in getattr(model, name).state_dict()}
        initialized = {key: value for key, value in model.state_dict().items() if key in expected}
        if expected & state.keys():
            raise ValueError("Common32 基线检查点包含新增细节分支的权重")
        state = state | initialized
    model.load_state_dict(state, strict=True)


def self_check(codec, variant, device, seed, bits=None):
    torch.manual_seed(seed)
    model = build_model(codec, variant)
    configure_precision(model, bits)
    model.to(device)
    x = torch.rand(1, 4, 3, 256, 256, device=device)
    shapes = {}

    def record_shape(name):
        def hook(module, inputs, output):
            shapes[name] = tuple(output.shape)
        return hook

    if variant in COMMON32_VARIANTS:
        common, individual, (encoder_aux, _) = model.encode_features(x)
        y, decoder_aux = model.decode_features(common, individual)
        aux = (encoder_aux + decoder_aux) * .5
        shapes = {"common": tuple(common.shape), "individual": tuple(individual.shape)}
    else:
        common_hook = model.common_quantizer.register_forward_hook(record_shape("common"))
        individual_hook = model.individual_quantizer.register_forward_hook(record_shape("individual"))
        y, aux, _ = model(x)
        common_hook.remove()
        individual_hook.remove()
    assert y.shape == x.shape and torch.isfinite(y).all() and torch.isfinite(aux)
    if variant == ALIGNED_VARIANT:
        aligned = importlib.import_module("mstvsc_aligned_codec")
        expected = {"common": (1, 1, aligned.COMMON_CHANNELS, 16, 16),
                    "individual": (1, 4, aligned.INDIVIDUAL_CHANNELS, 8, 8)}
        branches = (model.common_projection, model.individual_downsample, model.individual_upsample)
    elif variant in COMMON32_VARIANTS:
        channels = common32_payload_channels(variant)
        expected = {"common": (1, 1, channels, 32, 32), "individual": (1, 3, channels, 32, 32)}
        branches = (model.common_delta, model.encoder_context.projection, model.decoder_context.projection)
        if variant in COMMON32_DETAIL_VARIANTS:
            branches += (model.detail_decoder,)
        if variant == COMMON32_DETAIL_VARIANT:
            branches += (model.detail_encoder,)
    else:
        channels, side = VARIANTS[variant]
        expected = {"common": (1, 1, 120, 8, 8), "individual": (1, 4, channels, side, side)}
        branches = (model.individual_extractor, model.individual_upsample)
    assert shapes == expected
    ((y - x).square().mean() + .01 * aux).backward()
    for branch in branches:
        gradients = [p.grad for p in branch.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert any(torch.count_nonzero(g).item() for g in gradients)
    model.eval()
    with torch.inference_mode():
        levels = 2**model_precision(model)
        quantized = model.common_quantizer(torch.linspace(-1, 1, 2 * levels + 1, device=device))
        assert quantized.unique().numel() == levels
        torch.testing.assert_close(model(x)[0], model(x)[0], rtol=0, atol=0)
    print(f"{variant}: {shapes}, {feature_budget(variant, model_precision(model))}, "
          f"parameters={sum(p.numel() for p in model.parameters()):,}, updates=0", flush=True)


def video_frame_count(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"无法打开视频 {path}")
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 4:
            raise ValueError(f"视频元数据不足一个 GOP {path}")
        return count
    finally:
        capture.release()


class VideoGops:
    def __init__(self, path, starts, preprocess):
        self.path = path
        self.starts = starts
        self.samples = []
        capture = cv2.VideoCapture(str(path))
        try:
            position = 0
            for start in starts:
                while position < start:
                    if not capture.grab():
                        raise ValueError(f"{path} 无法到达源帧 {position}")
                    position += 1
                frames = []
                for _ in range(4):
                    ok, frame = capture.read()
                    if not ok:
                        raise ValueError(f"{path} 无法读取源帧 {position}")
                    frames.append(frame)
                    position += 1
                x, mask, _ = preprocess(frames, 256)
                self.samples.append(((x[0] * 255).round().to(torch.uint8), mask[0]))
        finally:
            capture.release()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        video, mask = self.samples[index]
        return {
            "video": video.float().div_(255),
            "valid_mask": mask,
            "sequence": str(self.path),
            "start": self.starts[index],
        }


def even_starts(first, stop, limit):
    candidates = list(range(first, stop - 3, 4))
    if not candidates:
        raise ValueError("指定区间不足一个完整 GOP")
    return [candidates[i] for i in np.linspace(0, len(candidates) - 1, min(limit, len(candidates)), dtype=int)]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def get_datasets(args):
    if args.reds_root:
        original = importlib.import_module("46_reds_multivideo_ablation").DeterministicCropDataset
        if getattr(args, "full_frame_reds", False):
            original = importlib.import_module("reds_full_frame_dataset").full_frame_dataset_type(original)
        train = original(args.reds_root / "train_sharp.zip", "train", args.train_sequences) if args.mode == "train" else None
        val = original(args.reds_root / "val_sharp.zip", "val", args.val_sequences)
        if train is not None:
            train.crop_seed = args.seed
            if args.train_gops_per_sequence < 25:
                starts = set(even_starts(0, 100, args.train_gops_per_sequence))
                if args.train_gops_per_sequence == 1:
                    starts = {48}
                train.rows = [row for row in train.rows if row["start"] in starts]
                train.manifest_sha256 = hashlib.sha256(json.dumps(train.rows, sort_keys=True).encode()).hexdigest()
        return train, val, {
            "protocol": "official REDS video-level split",
            "train": train.description() if train is not None else None,
            "validation": val.description(),
        }
    prep = importlib.import_module("57_full_frame_preprocessing").frames_to_full_gop
    count = video_frame_count(args.video)
    train_hash = digest(args.video)
    if args.val_video:
        val_path = args.val_video
        val_hash = digest(val_path)
        if val_hash == train_hash:
            raise ValueError("--val-video 必须提供不同的视频。使用同视频时间划分请省略此参数")
        protocol = "separate source videos"
        train_stop, val_start, val_stop = count, 0, video_frame_count(val_path)
    else:
        val_path, val_hash = args.video, train_hash
        protocol = "same-video temporal split, 16-frame gap"
        train_stop = int(count * .8) // 4 * 4
        val_start, val_stop = train_stop + 16, count
    train_starts = even_starts(0, train_stop, args.train_gops) if args.mode == "train" else []
    val_starts = even_starts(val_start, val_stop, args.val_gops)
    train = VideoGops(args.video, train_starts, prep) if train_starts else None
    val = VideoGops(val_path, val_starts, prep)
    return train, val, {
        "protocol": protocol, "train_video": str(args.video), "validation_video": str(val_path),
        "train_sha256": train_hash, "validation_sha256": val_hash,
        "train_starts": train_starts, "validation_starts": val_starts,
    }


def batch_error(prediction, target, batch):
    squared = (prediction - target).square()
    if "valid_mask" not in batch:
        return squared, None
    mask = batch["valid_mask"].to(target.device).expand_as(target)
    return squared.masked_fill(~mask, 0), mask


def spatial_gradient_mse(residual, mask):
    horizontal = residual.diff(dim=-1).square()
    vertical = residual.diff(dim=-2).square()
    if mask is None:
        return (horizontal.sum() + vertical.sum()) / (horizontal.numel() + vertical.numel())
    valid_horizontal = mask[..., 1:] & mask[..., :-1]
    valid_vertical = mask[..., 1:, :] & mask[..., :-1, :]
    error = horizontal.masked_fill(~valid_horizontal, 0).sum() + vertical.masked_fill(~valid_vertical, 0).sum()
    count = valid_horizontal.sum() + valid_vertical.sum()
    return error / count.clamp_min(1)


def psnr(mse):
    return -10 * math.log10(max(mse, 1e-12))


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    rows = []
    for batch in loader:
        x = batch["video"].to(device)
        squared, mask = batch_error(model(x)[0], x, batch)
        errors = squared.flatten(1).sum(1, dtype=torch.float64).tolist()
        n = [x[0].numel()] * len(x) if mask is None else mask.flatten(1).sum(1).tolist()
        changes = (x[:, 1:] - x[:, :-1]).square()
        if mask is not None:
            valid = mask[:, 1:] & mask[:, :-1]
            motion = changes.masked_fill(~valid, 0).flatten(1).sum(1) / valid.flatten(1).sum(1)
        else:
            motion = changes.flatten(1).mean(1)
        for seq, start, error, pixels, movement in zip(
            batch["sequence"], batch["start"], errors, n, motion.tolist()
        ):
            mse = error / pixels
            if not math.isfinite(mse):
                raise RuntimeError("验证 MSE 非有限")
            rows.append({
                "sequence": seq, "start": int(start), "sse": error, "pixels": pixels,
                "mse": mse, "psnr_db": psnr(mse), "motion_mse": movement,
            })
    mse = sum(row["sse"] for row in rows) / sum(row["pixels"] for row in rows)
    high_motion = sorted(rows, key=lambda row: row["motion_mse"], reverse=True)[:math.ceil(len(rows) / 4)]
    motion_mse = sum(row["sse"] for row in high_motion) / sum(row["pixels"] for row in high_motion)
    return {
        "mse": mse, "psnr_db": psnr(mse), "gops": len(rows),
        "p05_gop_psnr_db": float(np.percentile([row["psnr_db"] for row in rows], 5)),
        "high_motion_psnr_db": psnr(motion_mse),
    }, rows


def write_json(path, info):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_metrics(directory, metrics, rows):
    with (directory / "per_gop.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(directory / "metrics.json", metrics)


def train_one(args, model, train, validation, directory, variant, data_info):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    progress_every = getattr(args, "progress_every", 0)
    spatial_gradient_weight = getattr(args, "spatial_gradient_weight", 0)
    history = []
    best = math.inf
    generator = torch.Generator()
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator)
    # Include epoch zero so training that regresses does not erase the initial baseline.
    for epoch in range(args.epochs + 1):
        if epoch:
            model.train()
            if hasattr(train, "current_epoch"):
                train.current_epoch = epoch
            generator.manual_seed(args.seed + epoch)
            for update, batch in enumerate(loader, start=1):
                x = batch["video"].to(args.device)
                optimizer.zero_grad(set_to_none=True)
                y, aux, _ = model(x)
                squared, mask = batch_error(y, x, batch)
                mse = squared.mean() if mask is None else squared.sum() / mask.sum()
                loss = mse + args.aux_weight * aux
                if spatial_gradient_weight:
                    loss = loss + spatial_gradient_weight * spatial_gradient_mse(y - x, mask)
                if not torch.isfinite(loss):
                    raise RuntimeError("训练损失非有限")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                if progress_every and (update % progress_every == 0 or update == len(loader)):
                    print(f"{variant} epoch={epoch}/{args.epochs} train={update}/{len(loader)}", flush=True)
        if progress_every:
            print(f"{variant} epoch={epoch}/{args.epochs} 验证开始 ({len(validation.dataset)} GOP)", flush=True)
        values, rows = evaluate(model, validation, args.device)
        values = dict(epoch=epoch, updates=epoch * len(loader), **values)
        history.append(values)
        payload = {
            "format": "individual_bottleneck_v1", "variant": variant, "epoch": epoch,
            "model": model.state_dict(), "data": data_info, "metrics": values,
            "quantization_bits": model_precision(model),
        }
        names = ["last"] if epoch else []
        if epoch == 0 or values["mse"] < best:
            best = values["mse"]
            names.append("best")
            write_metrics(directory, values, rows)
        for name in names:
            tmp = directory / f"{name}.tmp"
            torch.save(payload, tmp)
            tmp.replace(directory / f"{name}.pt")
        write_json(directory / "history.json", history)
        print(f"{variant} epoch={epoch}/{args.epochs} val={values['psnr_db']:.3f} dB "
              f"P05={values['p05_gop_psnr_db']:.3f} dB, updates={values['updates']}", flush=True)
    return min(history, key=lambda row: row["mse"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("check", "train", "evaluate"))
    p.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument("--variant", choices=("all", *VARIANTS, ALIGNED_VARIANT, *COMMON32_VARIANTS), default="all")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--video", type=Path)
    p.add_argument("--val-video", type=Path)
    p.add_argument("--reds-root", type=Path)
    p.add_argument("--full-frame-reds", action="store_true", help="REDS 整帧等比例缩放并排除补边像素")
    p.add_argument("--quantization-bits", type=int, choices=(3, 4, 6, 8), help="特征量化位宽，评测默认读取权重记录")
    p.add_argument("--detail-quantization-bits", type=int, choices=(3, 4, 6, 8),
                   help="仅用于宽特征版 evaluate，覆盖细节分支的量化位宽")
    p.add_argument("--feature-reference", choices=("clipped_float32", "float32"),
                   help="仅用于 evaluate，以不舍入的浮点特征诊断量化误差")
    p.add_argument("--train-gops", type=int, default=64)
    p.add_argument("--val-gops", type=int, default=32)
    p.add_argument("--train-sequences", type=int, default=0)
    p.add_argument("--val-sequences", type=int, default=0)
    p.add_argument("--train-gops-per-sequence", type=int, choices=range(1, 26), default=25, metavar="1-25",
                   help="REDS 每个训练视频均匀抽取的 GOP 数，默认全部 25 个")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--progress-every", type=int, default=0, help="每隔指定更新步数打印训练进度，0 表示仅打印每轮结果")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--aux-weight", type=float, default=.01)
    p.add_argument("--spatial-gradient-weight", type=float, default=0,
                   help="仅用于 train，加入有效区域的水平和垂直 RGB 差分 MSE")
    p.add_argument("--init-checkpoint", type=Path, help="可信 Step40/56 权重，只迁移共享主干")
    p.add_argument("--warm-start-checkpoint", type=Path,
                   help="使用同一变体或从 Common32 初始化细节版，重建 Adam")
    p.add_argument("--checkpoint", action="append", type=Path, help="evaluate 可重复指定本脚本的 best.pt")
    p.add_argument("--output-root", type=Path)
    args = p.parse_args()
    if args.mode != "check" and (bool(args.video) == bool(args.reds_root)):
        p.error("请指定 --video 或 --reds-root 两者之一")
    if args.val_video and not args.video:
        p.error("--val-video 需要 --video")
    if args.init_checkpoint and args.mode != "train":
        p.error("--init-checkpoint 只用于 train")
    if args.warm_start_checkpoint and (args.mode != "train" or args.variant == "all" or args.init_checkpoint):
        p.error("--warm-start-checkpoint 需要 train 和单一 --variant，且与 --init-checkpoint 互斥")
    if args.full_frame_reds and not args.reds_root:
        p.error("--full-frame-reds 需要 --reds-root")
    if args.feature_reference and (args.mode != "evaluate" or args.quantization_bits is not None):
        p.error("--feature-reference 仅用于 evaluate，且与 --quantization-bits 互斥")
    if args.detail_quantization_bits is not None and (args.mode != "evaluate" or args.feature_reference):
        p.error("--detail-quantization-bits 仅用于量化 evaluate")
    if bool(args.checkpoint) != (args.mode == "evaluate"):
        p.error("--checkpoint 用于 evaluate，至少提供一个")
    if min(args.epochs, args.train_gops, args.val_gops, args.batch_size) < 1:
        p.error("轮数、GOP 数和 batch-size 必须为正")
    if args.train_gops_per_sequence != 25 and (args.mode != "train" or not args.reds_root):
        p.error("--train-gops-per-sequence 仅用于 REDS 训练")
    if not math.isfinite(args.spatial_gradient_weight) or args.spatial_gradient_weight < 0:
        p.error("--spatial-gradient-weight 必须是非负有限数")
    if args.spatial_gradient_weight and args.mode != "train":
        p.error("--spatial-gradient-weight 仅用于 train")
    if args.progress_every < 0:
        p.error("--progress-every 必须大于等于 0")
    if min(args.train_sequences, args.val_sequences) < 0 or not (
        math.isfinite(args.lr) and args.lr > 0 and math.isfinite(args.aux_weight) and args.aux_weight >= 0
    ):
        p.error("序列数、学习率或辅助损失权重不合法")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("当前 Python 环境的 CUDA 不可用")
    root = args.project_root.resolve()
    sys.path[:0] = [str(root / "tools"), str(root / "step")]
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    codec = importlib.import_module("40_residual_full_codec")
    variants = tuple(VARIANTS) if args.variant == "all" else (args.variant,)
    if args.mode == "check":
        for name in variants:
            self_check(codec, name, args.device, args.seed, args.quantization_bits)
        return

    train, val, info = get_datasets(args)
    validation = DataLoader(val, batch_size=args.batch_size, shuffle=False)
    out = (args.output_root or root / "outputs/step58_individual_bottleneck") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(f"输出目录 {out}", flush=True)
    write_json(out / "config.json", {"arguments": vars(args) | {
        key: str(value.resolve()) for key, value in vars(args).items() if isinstance(value, Path)
    } | {"checkpoint": [str(path.resolve()) for path in (args.checkpoint or [])]},
        "data": info, "packet_loss": 0, "quantization": "clamp/noise training; clamp/round eval, bit depth in results"})
    results = []
    if args.mode == "train":
        # The project's Step40/56 checkpoints also contain NumPy RNG state.
        # Load these only when the caller explicitly provides a trusted local file.
        saved = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False) if args.init_checkpoint else None
        warm = None
        if args.warm_start_checkpoint:
            warm = torch.load(args.warm_start_checkpoint, map_location="cpu", weights_only=True)
            source_variant = warm.get("variant")
            can_expand = source_variant == COMMON32_VARIANT and args.variant in COMMON32_DETAIL_VARIANTS
            compatible = source_variant == args.variant or can_expand
            if warm.get("format") != "individual_bottleneck_v1" or not compatible:
                p.error("续训权重必须来自同一变体，或用于从 Common32 初始化细节版")
            warm_bits = checkpoint_precision(warm)
            if args.quantization_bits is not None and args.quantization_bits != warm_bits:
                p.error("续训位宽必须与检查点一致")
        for name in variants:
            torch.manual_seed(args.seed)
            model = build_model(codec, name)
            if saved is not None:
                initialize_trunk(model, saved)
            if warm is not None:
                load_warm_start(model, warm, name)
            configure_precision(model, warm_bits if warm is not None else args.quantization_bits)
            model = model.to(args.device)
            torch.manual_seed(args.seed)
            directory = out / name
            directory.mkdir()
            best = train_one(args, model, train, validation, directory, name, info)
            results.append({"variant": name, **feature_budget(name, model_precision(model)), **best})
            write_json(out / "comparison.json", results)
    else:
        for index, path in enumerate(args.checkpoint):
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved.get("format") != "individual_bottleneck_v1":
                p.error(f"需要本脚本生成的检查点 {path}")
            name = saved["variant"]
            if args.detail_quantization_bits is not None and name != COMMON32_WIDE_VARIANT:
                p.error("--detail-quantization-bits 需要宽特征版检查点")
            model = build_model(codec, name)
            configure_precision(model, args.quantization_bits or checkpoint_precision(saved),
                                detail_bits=args.detail_quantization_bits)
            model.load_state_dict(saved["model"], strict=True)
            bits = model_precision(model)
            budget_info = feature_budget(name, bits, detail_bits=args.detail_quantization_bits)
            if args.feature_reference:
                if name not in COMMON32_VARIANTS:
                    p.error("浮点参考目前只支持 Common32 系列")
                for key in quantizer_names(model):
                    quantizer = getattr(model, key)
                    replacement = (nn.Hardtanh(quantizer.min_value, quantizer.max_value)
                                   if args.feature_reference == "clipped_float32" else nn.Identity())
                    setattr(model, key, replacement)
                budget_info.update(feature_reference=args.feature_reference, quantization_bits=None,
                                   feature_bytes_per_gop=None)
            directory = out / f"{index:02d}_{name}"
            directory.mkdir()
            values, rows = evaluate(model.to(args.device), validation, args.device)
            write_metrics(directory, values, rows)
            results.append({"variant": name, "checkpoint": str(path.resolve()),
                            **budget_info, **values})
            write_json(out / "comparison.json", results)
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
