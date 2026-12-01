"""Measure lossless packet sizes and zero-fill loss for a spatial32c32 checkpoint."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import struct
import sys
import zlib
import importlib

import cv2
import numpy as np
import torch

from experiment_paths import OUTPUTS, PROJECT, checkpoint_path, output_directory
from run_step58_subset import open_subset
from spatial32_codec import NAME, register


HEADER = struct.Struct("!IBHH")
IPV4_UDP_BYTES = 28
SYMBOLS_PER_PACKET = 3072
RATES = (0.05, 0.10)


def encode(gop, codes, pack, *, compress=True):
    packets = []
    for packet_id, chunk in enumerate(codes.split(SYMBOLS_PER_PACKET)):
        raw = pack(chunk).numpy().tobytes()
        options = (raw, zlib.compress(raw), zlib.compress(chunk.numpy().tobytes())) if compress else (raw,)
        method = min(range(len(options)), key=lambda index: len(options[index]))
        header = HEADER.pack(gop, method, packet_id, chunk.numel())
        packets.append(header + options[method])
    return packets


def decode(gop, packets, count, unpack):
    codes = torch.zeros(count, dtype=torch.uint8)
    valid = torch.zeros(count, dtype=torch.bool)
    for packet in packets:
        if packet is None:
            continue
        packet_gop, method, packet_id, length = HEADER.unpack_from(packet)
        start = packet_id * SYMBOLS_PER_PACKET
        expected = min(SYMBOLS_PER_PACKET, count - start)
        if packet_gop != gop or start >= count or length != expected or valid[start]:
            raise ValueError("Packet identity, index, length or duplication is invalid")
        payload = packet[HEADER.size:]
        if method == 1:
            payload = zlib.decompress(payload)
        if method == 2:
            payload = zlib.decompress(payload)
            if len(payload) != length:
                raise ValueError("Invalid code-byte payload length")
            chunk = torch.from_numpy(np.frombuffer(payload, dtype=np.uint8).copy())
        elif method in (0, 1):
            if len(payload) != (length * 3 + 7) // 8:
                raise ValueError("Invalid packed payload length")
            chunk = unpack(torch.from_numpy(np.frombuffer(payload, dtype=np.uint8).copy()), length)
        else:
            raise ValueError("Unknown packet coding method")
        if chunk.numel() != length or torch.any(chunk > 7):
            raise ValueError("Packet contains invalid symbol values")
        codes[start:start + length] = chunk
        valid[start:start + length] = True
    return codes, valid


def metrics(rows):
    mse = sum(row["sse"] for row in rows) / sum(row["pixels"] for row in rows)
    return {"mse": mse, "psnr_db": -10 * math.log10(max(mse, 1e-12)),
            "gops_ge_27": sum(row["psnr_db"] >= 27 for row in rows), "gops": len(rows)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--subset", type=Path, action="append", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--interleave", action="store_true",
                        help="Shuffle symbols with a fixed GOP permutation before packetization")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "spatial32_packet_benchmark")
    args = parser.parse_args()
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
    args.checkpoint = checkpoint_path(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved.get("variant") != NAME:
        raise ValueError(f"Expected checkpoint for {NAME}")
    model = runner.build_model(codec, NAME)
    model.load_state_dict(saved["model"], strict=True)
    model.to(args.device).eval()
    quantizer = model.quantizer
    if quantizer.bits != 3:
        raise ValueError("Expected a three-bit quantizer")
    out = output_directory(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(f"Output {out.resolve()}", flush=True)
    summaries = []
    order = inverse = None
    for subset_no, path in enumerate(args.subset):
        data = open_subset(dataset_type, path / "sharp_subset.zip", path / "manifest.json", "val")
        rows = {"zero_loss": []} | {str(rate): [] for rate in RATES}
        byte_rows = []
        for gop, sample in enumerate(data):
            x = sample["video"].to(args.device)
            latent = model.to_latent(model.spatial_encoder(x))
            clamped = latent.clamp(quantizer.min_value, quantizer.max_value)
            codes = ((clamped - quantizer.min_value) / quantizer.step_size).round().byte().cpu().flatten()
            if args.interleave:
                if order is None:
                    generator = torch.Generator().manual_seed(20261129)
                    order = torch.randperm(codes.numel(), generator=generator)
                    inverse = torch.argsort(order)
                codes = codes[order]
            packets = encode(gop, codes, packing.pack_3bit)
            payload_bytes = sum(len(packet) - HEADER.size for packet in packets)
            padding_adjusted_raw = sum((min(SYMBOLS_PER_PACKET, len(codes) - start) * 3 + 7) // 8
                                       for start in range(0, len(codes), SYMBOLS_PER_PACKET))
            overhead = len(packets) * (HEADER.size + IPV4_UDP_BYTES)
            if any(len(packet) + IPV4_UDP_BYTES > 1500 for packet in packets):
                raise ValueError("Packet exceeds the configured IPv4 MTU")
            byte_rows.append({"sequence": sample["sequence"], "start": sample["start"],
                              "packets": len(packets), "raw_payload_bytes": padding_adjusted_raw,
                              "lossless_payload_bytes": payload_bytes,
                              "raw_wire_bytes": padding_adjusted_raw + overhead,
                              "lossless_wire_bytes": payload_bytes + overhead})
            uniforms = np.random.default_rng([args.seed, subset_no, gop]).random(len(packets))
            for key, rate in [("zero_loss", 0.0), *[(str(rate), rate) for rate in RATES]]:
                received_packets = [packet if uniforms[i] >= rate else None for i, packet in enumerate(packets)]
                restored, valid = decode(gop, received_packets, len(codes), packing.unpack_3bit)
                if not torch.equal(restored[valid], codes[valid]):
                    raise ValueError("Received codes changed during round trip")
                if rate == 0.0 and not valid.all():
                    raise ValueError("Zero-loss round trip lost a symbol")
                if inverse is not None:
                    restored, valid = restored[inverse], valid[inverse]
                restored = restored.to(args.device, dtype=latent.dtype).reshape_as(latent)
                restored = quantizer.min_value + restored * quantizer.step_size
                if rate == 0.0:
                    torch.testing.assert_close(restored, quantizer(latent), rtol=0, atol=0)
                restored.masked_fill_(~valid.to(args.device).reshape_as(latent), 0)
                y = model.spatial_decoder(model.from_latent(restored))
                sse = (y - x).square().sum(dtype=torch.float64).item()
                rows[key].append({"sequence": sample["sequence"], "start": sample["start"],
                                  "lost_packets": sum(packet is None for packet in received_packets),
                                  "sse": sse, "pixels": x.numel(), "psnr_db": runner.psnr(sse / x.numel())})
        data.close()
        total = {key: sum(row[key] for row in byte_rows) for key in (
            "raw_payload_bytes", "lossless_payload_bytes", "raw_wire_bytes", "lossless_wire_bytes", "packets")}
        summary = {"subset": str(path), "gops": len(byte_rows), "totals": total,
                   "wire_saving_pct": 100 * (1 - total["lossless_wire_bytes"] / total["raw_wire_bytes"]),
                   "quality": {key: metrics(value) | {
                       "actual_loss_rate": sum(row["lost_packets"] for row in value) / total["packets"]
                   } for key, value in rows.items()}}
        summaries.append(summary)
        runner.write_json(out / "comparison.json", {"checkpoint": str(args.checkpoint.resolve()),
                          "seed": args.seed, "interleaved": args.interleave,
                          "ipv4_udp_bytes_per_packet": IPV4_UDP_BYTES,
                          "application_header_bytes_per_packet": HEADER.size, "results": summaries})
        runner.write_json(out / f"{subset_no:02d}_per_gop.json", {"bytes": byte_rows, "quality": rows})
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
