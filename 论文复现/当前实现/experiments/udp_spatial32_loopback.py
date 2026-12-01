"""Replay interleaved 3-bit packets through local UDP and export reconstructed frames."""

import argparse
from collections import Counter
from datetime import datetime
import importlib
import json
from pathlib import Path
import socket
import sys
import time

import cv2
import numpy as np
import torch

import bench_spatial32_packets as packet
from experiment_paths import OUTPUTS, checkpoint_path, output_directory
from evaluate_spatial32_recovery_burst import load_models
from run_step58_subset import HERE, PROJECT, open_subset
from spatial32_codec import NAME, register
from train_spatial32_recovery import SHAPE, packet_layout, reconstruct, summarize


RATES = (0.0, 0.10, 0.20)


def transfer(sender, receiver, datagrams, dropped):
    sent = [value for value, drop in zip(datagrams, dropped, strict=True) if not drop]
    started = time.perf_counter()
    for value in sent:
        if sender.send(value) != len(value):
            raise OSError("UDP send did not accept the complete datagram")
    received = [receiver.recv(1500) for _ in sent]
    elapsed = time.perf_counter() - started
    if Counter(received) != Counter(sent):
        raise RuntimeError("Unexpected UDP payload change, loss or duplication")
    return received, sum(map(len, sent)), elapsed


def frame_panel(x, zero, recovery, frame, label, titles=("Reference", "UDP zero-fill", "UDP recovery")):
    views = []
    for title, signal in zip(titles, (x, zero, recovery), strict=True):
        rgb = signal[frame].clamp(0, 1).mul(255).round().byte().cpu().permute(1, 2, 0).numpy()
        view = np.zeros((294, 256, 3), dtype=np.uint8)
        view[38:] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(view, title, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, .46, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(view, label, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, .37, (205, 220, 225), 1, cv2.LINE_AA)
        views.append(view)
    return np.concatenate(views, axis=1)


@torch.inference_mode()
def verify_subset(model, recovery, data, layout, packing, device, seed, index, sockets,
                  output_video, limit):
    sender, receiver = sockets
    order, inverse, slots, packet_count = layout
    quantizer = model.quantizer
    rows = []
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (768, 294))
    if not writer.isOpened():
        raise OSError(f"Cannot open video writer for {output_video}")
    try:
        for gop in range(limit):
            sample = data[gop]
            x = sample["video"].to(device)
            latent = model.to_latent(model.spatial_encoder(x))
            codes = ((latent.clamp(quantizer.min_value, quantizer.max_value) - quantizer.min_value)
                     / quantizer.step_size).round().byte().cpu().flatten()
            datagrams = packet.encode(gop, codes[order], packing.pack_3bit)
            if len(datagrams) != packet_count or any(
                len(value) + packet.IPV4_UDP_BYTES > 1500 for value in datagrams
            ):
                raise RuntimeError("Unexpected datagram count or IP MTU")
            draws = np.random.default_rng([seed, index, gop]).random(packet_count)
            start = np.random.default_rng([seed, index, gop, 1]).integers(packet_count)
            distances = (np.arange(packet_count) - start) % packet_count
            for rate in RATES:
                drop = distances < int((draws < rate).sum())
                received_packets, sent_bytes, elapsed = transfer(sender, receiver, datagrams, drop)
                restored, valid = packet.decode(gop, received_packets, codes.numel(), packing.unpack_3bit)
                restored = restored[inverse]
                valid = valid[inverse]
                if not torch.equal(restored[valid], codes[valid]):
                    raise RuntimeError("Received feature codes differ from the sender")
                if not np.array_equal((~valid).numpy().reshape(SHAPE), drop[slots]):
                    raise RuntimeError("UDP reconstruction mask differs from the injected loss mask")
                features = restored.to(device, dtype=latent.dtype).reshape_as(latent)
                features = quantizer.min_value + features * quantizer.step_size
                mask = ~valid.to(device).reshape_as(latent)
                features.masked_fill_(mask, 0)
                repaired = recovery(features, mask)
                if not torch.equal(features[~mask], repaired[~mask]):
                    raise RuntimeError("Recovery modified received features")
                if rate == 0.0:
                    torch.testing.assert_close(repaired, quantizer(latent), rtol=0, atol=0)
                zero_fill = reconstruct(model, features)
                enhanced = reconstruct(model, repaired)
                zero_sse = (zero_fill - x).square().sum(dtype=torch.float64).item()
                recovery_sse = (enhanced - x).square().sum(dtype=torch.float64).item()
                rows.append({"sequence": sample["sequence"], "start": sample["start"], "seed": seed,
                             "rate": rate, "lost_packets": int(drop.sum()), "packets": packet_count,
                             "pixels": x.numel(), "zero_fill_sse": zero_sse, "recovery_sse": recovery_sse,
                             "sent_udp_payload_bytes": sent_bytes,
                             "estimated_sent_ipv4_bytes": sent_bytes + len(received_packets) * packet.IPV4_UDP_BYTES,
                             "loopback_ms": 1000 * elapsed})
                if rate == .10:
                    for frame in range(len(x)):
                        label = f"{sample['sequence']} f{sample['start']+frame} loss {int(drop.sum())}/{packet_count}"
                        writer.write(frame_panel(x, zero_fill, enhanced, frame, label))
    finally:
        writer.release()
    video = cv2.VideoCapture(str(output_video))
    try:
        decoded = 0
        while video.grab():
            decoded += 1
        if decoded != 4 * limit:
            raise RuntimeError(f"Unexpected exported video frame count: {decoded}")
    finally:
        video.release()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recovery-checkpoint", required=True, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-root", type=Path, default=OUTPUTS / "spatial32_udp_loopback")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.seed < 0:
        p.error("seed must be nonnegative")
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
    args.recovery_checkpoint = checkpoint_path(args.recovery_checkpoint)
    model, recovery, config, epoch = load_models(args.recovery_checkpoint, args.device, codec, runner)
    layout = packet_layout()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender, socket.socket(
        socket.AF_INET, socket.SOCK_DGRAM
    ) as receiver:
        receiver.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        receiver.bind(("127.0.0.1", 0))
        sender.bind(("127.0.0.1", 0))
        sender.connect(receiver.getsockname())
        receiver.connect(sender.getsockname())
        receiver.settimeout(2.0)
        out = output_directory(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True)
        print(f"Output {out.resolve()}", flush=True)
        result = {
            "stage1_checkpoint": config["stage1_checkpoint"],
            "recovery_checkpoint": str(args.recovery_checkpoint.resolve()),
            "recovery_epoch": epoch, "seed": args.seed, "smoke": args.smoke,
            "transport": "IPv4 UDP loopback, single process, per-GOP circular burst injected before send",
            "evaluations": [],
        }
        for index, subset in enumerate(("test_12x2", "test_6x4")):
            path = HERE / subset
            data = open_subset(dataset_type, path / "sharp_subset.zip", path / "manifest.json", "val")
            try:
                video = out / f"{subset}_comparison_10pct.mp4"
                rows = verify_subset(model, recovery, data, layout, packing, args.device, args.seed, index,
                                     (sender, receiver), video, 1 if args.smoke else len(data))
            finally:
                data.close()
            summary = summarize(rows, runner.psnr)
            for row in summary:
                group = [item for item in rows if item["rate"] == row["nominal_loss_rate"]]
                row["udp_payload_bytes"] = sum(item["sent_udp_payload_bytes"] for item in group)
                row["estimated_ipv4_bytes"] = sum(item["estimated_sent_ipv4_bytes"] for item in group)
            evaluations = {"subset": subset, "comparison_video": str(video.resolve()), "results": summary}
            result["evaluations"].append(evaluations)
            runner.write_json(out / f"{subset}_per_gop.json", rows)
            runner.write_json(out / "comparison.json", result)
            print(json.dumps(evaluations, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
