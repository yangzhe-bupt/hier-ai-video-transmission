"""Verify a trained 3-bit wide stream over localhost UDP at 96 KiB per GOP."""

import argparse
from datetime import datetime
import importlib
from pathlib import Path
import socket
import sys

import cv2
import torch

from evaluate_6bit_packet_erasure import load_codec
from evaluate_spatial32_clean import masked_sse, progress
from experiment_paths import HERE, OUTPUTS, PROJECT, checkpoint_path, output_directory
from udp_6bit_common32_loopback import PACKET_COUNT, PACKET_PAYLOAD_BYTES, PAYLOAD_BYTES, transact
from udp_spatial32_adaptive import open_video
from udp_spatial32_loopback import frame_panel


BITS = 3
WIDE_CHECKPOINT = OUTPUTS / (
    "mstvsclike_common32_wide_3bit_finetune/20261130_213416/training/20261130_213435_558308/"
    "mstvsclike_common32_wide_detail/best.pt"
)
NARROW_CHECKPOINT = OUTPUTS / (
    "mstvsclike_common32_capacity_pilot/20261130_012707/training/base_96kib/20261130_012711_865487/"
    "mstvsclike_common32/best.pt"
)


def load_wide_codec(runner, codec, path, device):
    path = checkpoint_path(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    variant = runner.COMMON32_WIDE_VARIANT
    if (state.get("format") != "individual_bottleneck_v1" or state.get("variant") != variant
            or runner.checkpoint_precision(state) != BITS):
        raise ValueError(f"Expected a trained {BITS}-bit checkpoint for {variant}: {path}")
    model = runner.build_model(codec, variant)
    runner.configure_precision(model, BITS)
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval().requires_grad_(False), path


@torch.inference_mode()
def round_trip(model, video, packing, sockets, gop):
    common, individual, _ = model.encode_features(video)
    levels = torch.cat((common, individual), dim=1)
    main_quantizer = model.common_quantizer
    layout = (BITS, main_quantizer.min_value, main_quantizer.max_value)
    for quantizer in (model.common_quantizer, model.individual_quantizer, model.detail_quantizer):
        if (quantizer.bits, quantizer.min_value, quantizer.max_value) != layout:
            raise ValueError("The lossless byte round trip requires one 3-bit range for both streams")
    low, step = main_quantizer.min_value, main_quantizer.step_size
    codes = ((levels - low) / step).round().to(torch.uint8).cpu()
    payload = packing.pack_3bit(codes).numpy().tobytes()
    if len(payload) != PAYLOAD_BYTES:
        raise RuntimeError(f"Expected {PAYLOAD_BYTES} packed bytes, got {len(payload)}")
    received, missing, transfer = transact(*sockets, gop, payload, (False,) * PACKET_COUNT, deadline=.25)
    if any(missing) or received != payload:
        raise RuntimeError(f"GOP {gop}: UDP payload did not arrive intact")
    received_bytes = torch.frombuffer(bytearray(received), dtype=torch.uint8)
    received_codes = packing.unpack_3bit(received_bytes, codes.numel()).reshape_as(codes)
    if not torch.equal(received_codes, codes):
        raise RuntimeError(f"GOP {gop}: 3-bit feature codes changed during transmission")
    received_levels = received_codes.to(device=video.device, dtype=levels.dtype) * step + low
    if not torch.equal(received_levels, levels):
        raise RuntimeError(f"GOP {gop}: unpacked feature values differ from the encoder")
    direct, _ = model.decode_features(common, individual)
    reconstructed, _ = model.decode_features(received_levels[:, :1], received_levels[:, 1:])
    if not torch.equal(direct, reconstructed):
        raise RuntimeError(f"GOP {gop}: direct and UDP-reconstructed RGB pixels differ")
    return reconstructed, transfer


@torch.inference_mode()
def verify_video(runner, models, packing, sockets, video, limit, device, directory):
    wide, narrow = models
    data, source = open_video(runner, video, limit)
    directory.mkdir()
    destination = directory / "comparison.mp4"
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), source["fps"], (768, 294))
    if not writer.isOpened():
        raise OSError(f"Cannot open MP4 writer: {destination}")
    rows = []
    try:
        for gop, sample in enumerate(progress(data, f"3-bit UDP {video.stem}")):
            x = sample["video"].unsqueeze(0).to(device)
            mask = sample["valid_mask"].unsqueeze(0).to(device).expand_as(x)
            pixels = int(mask.sum().item())
            reconstructed, transfer = round_trip(wide, x, packing, sockets, gop)
            baseline = narrow(x)[0]
            narrow_sse = masked_sse(baseline, x, mask).item()
            wide_sse = masked_sse(reconstructed, x, mask).item()
            score = runner.psnr(wide_sse / pixels)
            rows.append({"start_frame": int(sample["start"]), "pixels": pixels, "narrow_sse": narrow_sse,
                         "wide_sse": wide_sse, "wide_psnr_db": score, **transfer})
            views = [signal.masked_fill(~mask, 0)[0] for signal in (x, baseline, reconstructed)]
            label = f"GOP {gop} | 96 KiB | wide {score:.2f} dB"
            for frame in range(4):
                writer.write(frame_panel(*views, frame, label,
                                         titles=("Reference", "Narrow 6-bit direct", "Wide 3-bit UDP")))
    finally:
        writer.release()

    capture = cv2.VideoCapture(str(destination))
    try:
        if not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != len(rows) * 4:
            raise RuntimeError(f"Unexpected output frame count in {destination}")
    finally:
        capture.release()
    pixels = sum(row["pixels"] for row in rows)
    narrow_score = runner.psnr(sum(row["narrow_sse"] for row in rows) / pixels)
    wide_score = runner.psnr(sum(row["wide_sse"] for row in rows) / pixels)
    summary = {"source": source, "gops": len(rows), "narrow_6bit_psnr_db": narrow_score,
               "wide_3bit_udp_psnr_db": wide_score, "gain_db": wide_score - narrow_score,
               "packets_sent": sum(row["packets_sent"] for row in rows),
               "packets_received": sum(row["packets_received"] for row in rows), "video": str(destination)}
    runner.write_json(directory / "comparison.json", {**summary, "per_gop": rows})
    print(f"{video.stem}: {narrow_score:.3f} -> {wide_score:.3f} dB | "
          f"{summary['packets_received']}/{summary['packets_sent']} packets verified", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=WIDE_CHECKPOINT)
    parser.add_argument("--narrow-checkpoint", type=Path, default=NARROW_CHECKPOINT)
    parser.add_argument("--video", type=Path, action="append", help="Repeat to verify additional videos")
    parser.add_argument("--max-gops", type=int, default=75)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "mstvsclike_common32_wide_3bit_udp")
    args = parser.parse_args()
    if args.max_gops < 1 or args.device == "cuda" and not torch.cuda.is_available():
        parser.error("A positive GOP count and the selected device are required")

    sys.path[:0] = [str(PROJECT / "tools"), str(PROJECT / "step"), str(HERE)]
    runner = importlib.import_module("stage1_codec")
    codec = importlib.import_module("40_residual_full_codec")
    packing = importlib.import_module("35_quantization_methods")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    wide, wide_checkpoint = load_wide_codec(runner, codec, args.checkpoint, args.device)
    narrow, narrow_checkpoint = load_codec(runner, codec, args.narrow_checkpoint, runner.COMMON32_VARIANT, args.device)
    videos = ([(video, args.max_gops) for video in args.video] if args.video else
              [(PROJECT / "data/03.mp4", min(24, args.max_gops)),
               (Path(r"D:\Datasets\Xiph\derf_cif\mobile_cif.y4m"), args.max_gops)])
    for video, _ in videos:
        if not video.is_file():
            parser.error(f"Video file missing: {video}")
    directory = output_directory(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory.mkdir(parents=True, exist_ok=False)
    print(f"Output {directory}", flush=True)
    report = {"transport": "localhost IPv4 UDP, no loss injected", "wide_checkpoint": str(wide_checkpoint),
              "narrow_checkpoint": str(narrow_checkpoint), "latent_bits": BITS,
              "feature_payload_bytes_per_gop": PAYLOAD_BYTES, "packet_payload_bytes": PACKET_PAYLOAD_BYTES,
              "packets_per_gop": PACKET_COUNT, "results": []}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        sender.bind(("127.0.0.1", 0))
        receiver.bind(("127.0.0.1", 0))
        sender.connect(receiver.getsockname())
        receiver.connect(sender.getsockname())
        for index, (video, limit) in enumerate(videos):
            trip = verify_video(runner, (wide, narrow), packing, (sender, receiver), video, limit,
                                args.device, directory / f"{index + 1:02d}_{video.stem}")
            report["results"].append(trip)
            runner.write_json(directory / "suite.json", report)


if __name__ == "__main__":
    main()
