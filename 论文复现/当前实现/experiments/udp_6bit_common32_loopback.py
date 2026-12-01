"""Run Common32 feature packets through a local IPv4 UDP sender and receiver."""

import argparse
from datetime import datetime
import importlib
import math
from pathlib import Path
import socket
import struct
import sys
from time import monotonic
import zlib

import cv2
import torch

from evaluate_6bit_packet_erasure import (PACKET_COUNT, PACKET_PAYLOAD_BYTES, decode_video, encode_levels,
                                         load_codec, packet_cases, packet_layout, unpack_received)
from evaluate_spatial32_clean import masked_sse, progress, refine_latent
from experiment_paths import HERE, OUTPUTS, PROJECT, checkpoint_path, output_directory
from spatial32_6bit_stream import BITS, PAYLOAD_BYTES, SHAPE, codes_from_levels, pack_codes
from udp_spatial32_adaptive import open_video
from udp_spatial32_loopback import frame_panel


HEADER = struct.Struct("!IHHI")
IPV4_UDP_BYTES = 28


def chunk_size(index):
    return min(PACKET_PAYLOAD_BYTES, PAYLOAD_BYTES - index * PACKET_PAYLOAD_BYTES)


def datagrams(payload, gop):
    if len(payload) != PAYLOAD_BYTES:
        raise ValueError("Invalid source payload length")
    for index in range(PACKET_COUNT):
        first = index * PACKET_PAYLOAD_BYTES
        body = payload[first:first + chunk_size(index)]
        yield HEADER.pack(gop, index, len(body), zlib.crc32(body)) + body


def collect(receiver, gop, deadline_seconds):
    received = {}
    deadline = monotonic() + deadline_seconds
    while len(received) != PACKET_COUNT:
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        receiver.settimeout(remaining)
        try:
            datagram = receiver.recv(1500)
        except socket.timeout:
            break
        if len(datagram) < HEADER.size:
            raise ValueError("Truncated UDP feature header")
        wire_gop, index, length, crc = HEADER.unpack_from(datagram)
        if wire_gop < gop:
            continue
        body = datagram[HEADER.size:]
        if (wire_gop != gop or index >= PACKET_COUNT or length != chunk_size(index)
                or len(body) != length or zlib.crc32(body) != crc):
            raise ValueError("Invalid UDP feature datagram")
        if received.setdefault(index, body) != body:
            raise ValueError("Conflicting UDP packets for the same index")
    return received


def transact(sender, receiver, gop, payload, lost, deadline):
    started = monotonic()
    sent = {}
    wire_bytes = 0
    for index, datagram in enumerate(datagrams(payload, gop)):
        if not lost[index]:
            if sender.send(datagram) != len(datagram):
                raise OSError("UDP failed to accept the entire datagram")
            sent[index] = datagram[HEADER.size:]
            wire_bytes += len(datagram) + IPV4_UDP_BYTES
    received = collect(receiver, gop, deadline)
    if received != sent:
        raise RuntimeError("Local UDP added loss or altered packets beyond the injected schedule")
    missing = [index not in received for index in range(PACKET_COUNT)]
    assembled = b"".join(received[index] if index in received else bytes(chunk_size(index))
                         for index in range(PACKET_COUNT))
    return assembled, missing, {"packets_sent": len(sent), "packets_received": len(received),
                                "ip_udp_and_app_bytes": wire_bytes, "send_and_collect_seconds": monotonic() - started}


@torch.no_grad()
def demonstrate(args, runner, model, recovery, variant, data, fps, sockets, out):
    order, inverse, slots = packet_layout()
    flags = torch.zeros(PACKET_COUNT, dtype=torch.bool, device=args.device)
    device_slots = torch.from_numpy(slots).to(args.device)
    output_video = out / "comparison.mp4"
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (768, 294))
    if not writer.isOpened():
        raise OSError(f"Cannot open video writer for {output_video}")
    rows = []

    def decode(levels):
        return decode_video(model, levels, variant)

    try:
        for index, sample in enumerate(progress(data, "Common32 UDP")):
            x = sample["video"].unsqueeze(0).to(args.device)
            mask = sample["valid_mask"].unsqueeze(0).to(args.device).expand_as(x)
            pixels = int(mask.sum().item())
            clean, bounds = encode_levels(model, x, variant)
            search = {}
            if args.refine_steps:
                unrefined_sse = masked_sse(decode(clean), x, mask).item()
                objective = None
                if args.robust_loss_weight:
                    # Search uses its own fixed masks, separate from the UDP trial draw.
                    search_masks = [torch.from_numpy(lost[slots]).to(args.device)
                                    for pattern, _, lost in packet_cases(args.robust_mask_seed, index, (args.loss_rate,))
                                    if pattern != "complete"]

                    def objective(levels, complete_sse):
                        damaged = []
                        for missing in search_masks:
                            received = levels.masked_fill(missing, 0)
                            repaired = recovery(received, missing)
                            damaged.append(masked_sse(decode(repaired), x, mask))
                        expected_sse = torch.stack(damaged).mean()
                        weight = args.robust_loss_weight
                        return (1 - weight) * complete_sse + weight * expected_sse

                results, clean = refine_latent(model, clean, x, mask, pixels, BITS, {args.refine_steps: "final"},
                                              args.refine_lr, keep_levels=True, quantizer=model.common_quantizer,
                                              decode=decode, objective=objective)
                best_sse, elapsed = results["final"]
                if not args.robust_loss_weight and best_sse > unrefined_sse + max(1e-8, 1e-7 * unrefined_sse):
                    raise RuntimeError("Feature search did not preserve the direct reconstruction candidate")
                search = {"unrefined_complete_sse": unrefined_sse,
                          "unrefined_complete_psnr_db": runner.psnr(unrefined_sse / pixels),
                          "feature_search_seconds": elapsed}
            codes = codes_from_levels(clean, bounds).cpu().flatten()[order].reshape(SHAPE)
            packed = pack_codes(codes)
            cases = list(packet_cases(args.seed, index, (args.loss_rate,)))
            zero_loss = cases[0][2]
            chosen_loss = zero_loss if args.loss_rate == 0 else next(case[2] for case in cases if case[0] == args.loss_pattern)
            intact_bytes, intact_missing, intact = transact(*sockets, 2 * index, packed, zero_loss, args.deadline)
            if any(intact_missing):
                raise RuntimeError("The zero-loss UDP reference is incomplete")
            intact_levels = unpack_received(intact_bytes, inverse, flags[device_slots], bounds, args.device)
            if not torch.equal(clean, intact_levels):
                raise RuntimeError("Zero-loss UDP changed quantized features")
            if not torch.equal(recovery(intact_levels, flags[device_slots]), clean):
                raise RuntimeError("Recovery changed the complete feature stream")
            buffer, missing_packets, transfer = transact(*sockets, 2 * index + 1, packed, chosen_loss, args.deadline)
            missing = torch.tensor(missing_packets, dtype=torch.bool, device=args.device)[device_slots]
            received = unpack_received(buffer, inverse, missing, bounds, args.device)
            if not torch.equal(received[~missing], clean[~missing]):
                raise RuntimeError("UDP changed an available feature")
            fixed = recovery(received, missing)
            if not torch.equal(fixed[~missing], received[~missing]):
                raise RuntimeError("Recovery changed a received feature")
            direct, zero, restored = [decode(levels) for levels in (intact_levels, received, fixed)]
            errors = [masked_sse(signal, x, mask).item() for signal in (direct, zero, restored)]
            row = {"source_start": int(sample["start"]), "pixels": pixels, "lost_packets": sum(missing_packets),
                   "missing_packet_ids": [i for i, absent in enumerate(missing_packets) if absent],
                   "complete_udp": intact, "tested_udp": transfer, **search}
            for key, sse in zip(("complete", "zero_fill", "recovered"), errors, strict=True):
                row[f"{key}_sse"] = sse
                row[f"{key}_psnr_db"] = runner.psnr(sse / pixels)
            rows.append(row)
            views = [signal.masked_fill(~mask, 0).squeeze(0) for signal in (x, zero, restored)]
            label = f"GOP {index}  {sum(missing_packets)}/{PACKET_COUNT} missing  {row['zero_fill_psnr_db']:.2f}->{row['recovered_psnr_db']:.2f} dB"
            for frame in range(4):
                writer.write(frame_panel(*views, frame, label))
    finally:
        writer.release()
    capture = cv2.VideoCapture(str(output_video))
    try:
        if not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != 4 * len(rows):
            raise RuntimeError("Incorrect number of frames in the comparison video")
    finally:
        capture.release()
    return rows, output_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--common-checkpoint", type=Path, required=True)
    parser.add_argument("--recovery-checkpoint", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--max-gops", type=int, default=24)
    parser.add_argument("--start-frame", type=int, default=0, help="First source frame of the continuous clip")
    parser.add_argument("--loss-rate", type=float, default=.1)
    parser.add_argument("--loss-pattern", choices=("random", "burst"), default="burst")
    parser.add_argument("--deadline", type=float, default=.1)
    parser.add_argument("--refine-steps", type=int, default=0, help="Optimize joint common and residual features before sending")
    parser.add_argument("--refine-lr", type=float, default=.05)
    parser.add_argument("--robust-loss-weight", type=float, default=0,
                        help="Weight for recovered RGB error under fixed search masks")
    parser.add_argument("--robust-mask-seed", type=int, default=2042)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS / "mstvsclike_common32_6bit_udp")
    args = parser.parse_args()
    if args.max_gops < 1 or min(args.seed, args.start_frame) < 0 or not 0 <= args.loss_rate <= 1:
        parser.error("Invalid GOP count, source frame, seed or loss rate")
    if not math.isfinite(args.deadline) or args.deadline <= 0:
        parser.error("UDP deadline must be finite and positive")
    if args.refine_steps < 0 or not math.isfinite(args.refine_lr) or args.refine_lr <= 0:
        parser.error("Invalid feature search steps or learning rate")
    if not 0 <= args.robust_loss_weight <= 1 or args.robust_mask_seed < 0:
        parser.error("Recovery objective weight must be between zero and one, with a nonnegative mask seed")
    if args.robust_loss_weight and (not args.refine_steps or not args.loss_rate or args.robust_mask_seed == args.seed):
        parser.error("Recovery-aware search needs refinement steps, a positive loss rate and a separate mask seed")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    sys.path[:0] = [str(HERE.parent), str(PROJECT / "tools"), str(PROJECT / "step")]
    runner = importlib.import_module("stage1_codec")
    codec = importlib.import_module("40_residual_full_codec")
    recovery_type = importlib.import_module("10_branch_recovery").PackedBranchRecovery
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    variant = runner.COMMON32_VARIANT
    model, parent = load_codec(runner, codec, args.common_checkpoint, variant, args.device)
    recovery_path = checkpoint_path(args.recovery_checkpoint)
    state = torch.load(recovery_path, map_location="cpu", weights_only=True)
    if (state.get("format") != "packed_6bit_branch_recovery_v1" or state.get("variant") != variant
            or state.get("stage1_sha256") != runner.digest(parent)):
        parser.error("Receiver weights must match the Common32 encoder and decoder checkpoint")
    recovery = recovery_type().to(args.device).eval().requires_grad_(False)
    recovery.load_state_dict(state["recovery"], strict=True)

    data, source = open_video(runner, args.video, args.max_gops, start_frame=args.start_frame)
    out = output_directory(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output {out}", flush=True)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        sender.bind(("127.0.0.1", 0))
        receiver.bind(("127.0.0.1", 0))
        sender.connect(receiver.getsockname())
        receiver.connect(sender.getsockname())
        rows, video = demonstrate(args, runner, model, recovery, variant, data, source["fps"], (sender, receiver), out)

    pixels = sum(row["pixels"] for row in rows)
    scores = {name: runner.psnr(sum(row[f"{name}_sse"] for row in rows) / pixels)
              for name in ("complete", "zero_fill", "recovered")}
    if args.refine_steps:
        scores["unrefined_complete"] = runner.psnr(sum(row["unrefined_complete_sse"] for row in rows) / pixels)
    runner.write_json(out / "comparison.json", {
        "stage1_checkpoint": str(parent), "recovery_checkpoint": str(recovery_path), "source": source,
        "transport": "real IPv4 UDP loopback; fixed losses injected by skipping selected sends",
        "loss_pattern": args.loss_pattern, "nominal_loss": args.loss_rate, "seed": args.seed,
        "packet_payload_bytes": PACKET_PAYLOAD_BYTES, "packets_per_gop": PACKET_COUNT,
        "feature_payload_bytes_per_gop": PAYLOAD_BYTES, "application_header_bytes": HEADER.size,
        "feature_search": {"steps": args.refine_steps, "lr": args.refine_lr,
                           "robust_loss_weight": args.robust_loss_weight,
                           "robust_mask_seed": args.robust_mask_seed if args.robust_loss_weight else None},
        "udp_deadline_seconds": args.deadline, "psnr_db": scores, "comparison_video": str(video), "gops": rows,
    })
    print(f"Complete {scores['complete']:.3f} dB | zero-fill {scores['zero_fill']:.3f} dB | recovered {scores['recovered']:.3f} dB", flush=True)


if __name__ == "__main__":
    main()
