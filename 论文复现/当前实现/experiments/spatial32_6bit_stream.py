"""Save spatial32c32 6-bit GOPs and reconstruct them in an independent process."""

import argparse
from datetime import datetime
import importlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluate_spatial32_clean import load_stage1, progress, quantized_levels, refine_latent
from experiment_paths import OUTPUTS, checkpoint_path, output_directory
from spatial32_codec import CHANNELS, NAME


FORMAT = "spatial32c32-6bit-v1"
BITS = 6
SHAPE = (4, CHANNELS, 32, 32)
PAYLOAD_BYTES = math.prod(SHAPE) * BITS // 8


def pack_codes(codes):
    values = codes.cpu().numpy()
    if values.shape != SHAPE or values.dtype != np.uint8 or values.max() >= 64:
        raise ValueError(f"Expected uint8 codes in [0, 63] with shape {SHAPE}")
    a, b, c, d = values.reshape(-1, 4).T
    packed = np.column_stack((a | ((b & 3) << 6), (b >> 2) | ((c & 15) << 4), (c >> 4) | (d << 2)))
    return packed.tobytes()


def unpack_codes(payload):
    if len(payload) != PAYLOAD_BYTES:
        raise ValueError(f"Expected {PAYLOAD_BYTES} packed bytes for a GOP")
    a, b, c = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 3).T
    codes = np.column_stack((a & 63, (a >> 6) | ((b & 15) << 2), (b >> 4) | ((c & 3) << 4), c >> 2))
    return torch.from_numpy(codes.reshape(SHAPE))


def quantizer_bounds(model):
    return [model.quantizer.min_value, model.quantizer.max_value]


def codes_from_levels(levels, bounds):
    low, high = bounds
    return ((levels - low) / ((high - low) / 63)).round().to(torch.uint8)


def decode_levels(codes, bounds, device):
    low, high = bounds
    return codes.to(device=device, dtype=torch.float32) * ((high - low) / 63) + low


def decode_frames(model, levels):
    return model.spatial_decoder(model.from_latent(levels))


def bgr(frame):
    rgb = frame.clamp(0, 1).mul(255).round().byte().cpu().permute(1, 2, 0).numpy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def write_png(path, image):
    success, png = cv2.imencode(".png", image)
    if not success:
        raise OSError(f"Could not encode {path}")
    path.write_bytes(png.tobytes())


def crop(frames, rect):
    top, left, height, width = rect
    return frames[..., top:top + height, left:left + width]


def preview(path, source, direct, refined, rect, frame_index, title):
    reference, direct, recovered = (crop(video[frame_index], rect) for video in (source, direct, refined))
    height, width = reference.shape[-2:]
    error = (recovered - reference).abs().mean(dim=0).mul(255 * 255 / 64).clamp(0, 255).round().byte().cpu().numpy()
    panels = (bgr(reference), bgr(direct), bgr(recovered), cv2.applyColorMap(error, cv2.COLORMAP_TURBO))
    output = np.zeros((height + 46, width * 4, 3), dtype=np.uint8)
    cv2.putText(output, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
    labels = ("Reference", "Direct 6-bit", "Decoded optimized 6-bit", "Mean RGB error 0-64/255")
    for index, (label, panel) in enumerate(zip(labels, panels, strict=True)):
        cv2.putText(output, label, (index * width + 6, 36), cv2.FONT_HERSHEY_SIMPLEX, .39, (255, 255, 255), 1, cv2.LINE_AA)
        output[46:, index * width:(index + 1) * width] = panel
    write_png(path, output)


def prepare_video(args, runner):
    source = args.video.resolve(strict=True)
    frame_count = runner.video_frame_count(source)
    starts = sorted(args.start_frame or runner.even_starts(0, frame_count, args.max_gops))
    if starts[0] < 0 or starts[-1] + 4 > frame_count or any(b - a < 4 for a, b in zip(starts, starts[1:])):
        raise ValueError("GOPs must be nonoverlapping and fit inside the source video")
    preprocess = importlib.import_module("57_full_frame_preprocessing").frames_to_full_gop
    print(f"Reading {len(starts)} GOPs from {source}", flush=True)
    return source, runner.VideoGops(source, starts, preprocess)


@torch.no_grad()
def encode(args, runner, model, checkpoint, out):
    source, samples = prepare_video(args, runner)
    bounds = quantizer_bounds(model)
    low, high = bounds
    records = []
    temporary = out / "payload.part"
    with temporary.open("wb") as stream:
        for sample in progress(samples, source.name):
            x = sample["video"].to(args.device)
            mask_cpu = sample["valid_mask"]
            y, xcoord = torch.where(mask_cpu[0, 0])
            rect = [int(y.min()), int(xcoord.min()), int(y.max() - y.min() + 1), int(xcoord.max() - xcoord.min() + 1)]
            mask = mask_cpu.to(args.device).expand_as(x)
            pixels = int(mask.sum().item())
            latent = model.to_latent(model.spatial_encoder(x))
            base_levels = quantized_levels(latent, model.quantizer, BITS)
            direct = decode_frames(model, base_levels)
            base_sse = (direct - x).square().masked_fill(~mask, 0).sum(dtype=torch.float64).item()
            scores, best = refine_latent(model, latent.clamp(low, high), x, mask, pixels, BITS,
                                         {args.refine_steps: "final"}, args.refine_lr, keep_levels=True)
            codes = codes_from_levels(best, bounds)
            payload = pack_codes(codes)
            restored = unpack_codes(payload)
            levels = decode_levels(restored, bounds, args.device)
            if not torch.equal(restored, codes.cpu()) or not torch.equal(levels, best):
                raise RuntimeError("6-bit code or dequantized level changed during round trip")
            recovered = decode_frames(model, levels)
            error = (recovered - x).square().masked_fill(~mask, 0)
            sse = error.sum(dtype=torch.float64).item()
            best_sse, seconds = scores["final"]
            if not math.isclose(sse, best_sse, rel_tol=1e-7, abs_tol=1e-8):
                raise RuntimeError("Decoded bitstream score differs from refinement score")
            stream.write(payload)
            record = {"source_start": sample["start"], "valid_rect_tlhw": rect, "rgb_samples": pixels,
                      "direct_sse": base_sse, "decoded_sse": sse, "direct_psnr_db": runner.psnr(base_sse / pixels),
                      "decoded_psnr_db": runner.psnr(sse / pixels), "search_and_decode_seconds": seconds}
            if args.preview:
                frame = error.flatten(1).sum(1).argmax().item()
                path = out / f"gop_{len(records):04d}_comparison.png"
                title = (f"Frame {sample['start'] + frame}   GOP PSNR {record['direct_psnr_db']:.2f} "
                         f"-> {record['decoded_psnr_db']:.2f} dB")
                preview(path, x, direct, recovered, rect, frame, title)
                record.update(preview=path.name, preview_frame=frame)
            records.append(record)
    payload = out / "payload.bin"
    temporary.replace(payload)
    if payload.stat().st_size != len(records) * PAYLOAD_BYTES:
        raise RuntimeError("Unexpected GOP payload size")
    manifest = {"format": FORMAT, "latent_shape": SHAPE, "bounds": bounds, "payload_bytes_per_gop": PAYLOAD_BYTES,
                "payload_sha256": runner.digest(payload), "checkpoint_sha256": runner.digest(checkpoint),
                "source": str(source), "search": {"steps": args.refine_steps, "lr": args.refine_lr}, "gops": records}
    runner.write_json(out / "manifest.json", manifest)
    pixels = sum(row["rgb_samples"] for row in records)
    direct_psnr = runner.psnr(sum(row["direct_sse"] for row in records) / pixels)
    decoded_psnr = runner.psnr(sum(row["decoded_sse"] for row in records) / pixels)
    print(f"Encoded {len(records)} GOPs, {PAYLOAD_BYTES} bytes/GOP, {direct_psnr:.3f} -> {decoded_psnr:.3f} dB", flush=True)


@torch.inference_mode()
def decode(args, runner, model, checkpoint, out):
    source = args.stream.resolve(strict=True)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    bounds = quantizer_bounds(model)
    if (manifest["format"] != FORMAT or tuple(manifest["latent_shape"]) != SHAPE
            or manifest["payload_bytes_per_gop"] != PAYLOAD_BYTES or bounds != manifest["bounds"]):
        raise ValueError("Incompatible bitstream format or quantizer")
    if runner.digest(checkpoint) != manifest["checkpoint_sha256"]:
        raise ValueError("Decoding requires the exact encoder checkpoint")
    records = manifest["gops"]
    payload = source / "payload.bin"
    if (not records or payload.stat().st_size != len(records) * PAYLOAD_BYTES
            or runner.digest(payload) != manifest["payload_sha256"]):
        raise ValueError("Bitstream length or SHA-256 is inconsistent with the manifest")
    for row in records:
        top, left, height, width = row["valid_rect_tlhw"]
        if not (top >= 0 and left >= 0 and height > 0 and width > 0 and top + height <= 256 and left + width <= 256):
            raise ValueError("Invalid decoded frame rectangle")
    written = []
    with payload.open("rb") as stream:
        for index, row in enumerate(progress(records, "Decoding")):
            codes = unpack_codes(stream.read(PAYLOAD_BYTES))
            frames = crop(decode_frames(model, decode_levels(codes, bounds, args.device)), row["valid_rect_tlhw"])
            path = out / f"gop_{index:04d}"
            path.mkdir()
            files = []
            for frame, image in enumerate(frames, start=row["source_start"]):
                filename = path / f"frame_{frame:08d}.png"
                write_png(filename, bgr(image))
                files.append(filename.relative_to(out).as_posix())
            written.append({"source_start": row["source_start"], "frames": files})
    runner.write_json(out / "decoded.json", {"stream": str(source), "payload_sha256": manifest["payload_sha256"], "gops": written})
    print(f"Decoded {len(written)} GOPs to lossless PNG files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--checkpoint", required=True, type=Path)
    common.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    common.add_argument("--output-root", type=Path)
    commands = parser.add_subparsers(dest="mode", required=True)
    sender = commands.add_parser("encode", parents=[common], help="Encode selected four-frame GOPs")
    sender.add_argument("--video", required=True, type=Path)
    sender.add_argument("--max-gops", type=int, default=3)
    sender.add_argument("--start-frame", type=int, action="append", help="Explicit source GOP start; repeat to select several")
    sender.add_argument("--refine-steps", type=int, default=64)
    sender.add_argument("--refine-lr", type=float, default=.05)
    sender.add_argument("--preview", action="store_true", help="Export an original/direct/decoded/error comparison per GOP")
    receiver = commands.add_parser("decode", parents=[common], help="Decode a saved stream without its source video")
    receiver.add_argument("--stream", required=True, type=Path)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.mode == "encode" and (args.max_gops < 1 or args.refine_steps < 1 or not math.isfinite(args.refine_lr) or args.refine_lr <= 0):
        parser.error("GOP count, search steps and learning rate must be positive")
    checkpoint = checkpoint_path(args.checkpoint)
    runner, model, saved = load_stage1(checkpoint, args.device)
    if saved["variant"] != NAME:
        parser.error(f"The {FORMAT} stream requires a {NAME} checkpoint")
    root = output_directory(args.output_root or OUTPUTS / f"spatial32_6bit_{args.mode}")
    out = root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output {out}", flush=True)
    operation = encode if args.mode == "encode" else decode
    operation(args, runner, model, checkpoint, out)


if __name__ == "__main__":
    main()
