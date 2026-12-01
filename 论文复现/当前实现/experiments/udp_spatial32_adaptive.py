"""Replay REDS clips or a continuous MP4 through local adaptive UDP."""

import argparse
from datetime import datetime
import importlib
import math
from pathlib import Path
import socket
import struct
import sys

import cv2
import numpy as np
import torch

import bench_spatial32_packets as packet
from experiment_paths import OUTPUTS, checkpoint_path, output_directory
from evaluate_spatial32_recovery_burst import load_models
from run_step58_subset import HERE, PROJECT, open_subset
from spatial32_codec import register
from train_spatial32_recovery import packet_layout, reconstruct
from udp_spatial32_loopback import frame_panel, transfer


SLOT = struct.Struct("!H")
FEEDBACK = struct.Struct("!IHH")
LEVELS = (0, 2, 4)
PROFILE = (0.02, 0.10, 0.20, 0.02)


def wire_size(payload):
    return SLOT.size + len(payload) + packet.IPV4_UDP_BYTES


def rank_packets(codes):
    chunks = codes.split(packet.SYMBOLS_PER_PACKET)
    full = [i for i, chunk in enumerate(chunks) if chunk.numel() == packet.SYMBOLS_PER_PACKET]
    return sorted(full, key=lambda i: -(chunks[i].float() - 3.5).square().mean().item())


def channel_trace(seed, gop, packet_count, probability):
    rng = np.random.default_rng([seed, gop])
    lost = rng.binomial(packet_count, probability)
    start = rng.integers(packet_count)
    return (np.arange(packet_count) - start) % packet_count < lost


def transact(sender, receiver, gop, original, ranking, copies, loss, silence):
    payloads = original + [original[index] for index in ranking[:copies]]
    datagrams = [SLOT.pack(index) + value for index, value in enumerate(payloads)]
    received, delivered_bytes, _ = transfer(sender, receiver, datagrams, loss[:len(datagrams)])
    unique = {}
    received_originals = 0
    count = len(original)
    for value in received:
        (slot,) = SLOT.unpack_from(value)
        content = value[SLOT.size:]
        _, _, packet_id, _ = packet.HEADER.unpack_from(content)
        if slot < count:
            received_originals += 1
        if unique.setdefault(packet_id, content) != content:
            raise ValueError("Conflicting original and replica payloads")
    feedback = None
    if not silence:
        message = FEEDBACK.pack(gop, count, received_originals)
        if receiver.send(message) != len(message):
            raise OSError("UDP feedback datagram was truncated")
        returned_gop, sent_count, received_count = FEEDBACK.unpack(sender.recv(FEEDBACK.size))
        if returned_gop != gop or sent_count != count or received_count > count:
            raise ValueError("Invalid or out-of-order UDP feedback")
        feedback = (sent_count - received_count) / sent_count
    return list(unique.values()), {
        "copies": copies, "planned_ipv4_bytes": sum(map(wire_size, payloads)),
        "received_udp_payload_bytes": delivered_bytes, "received_feature_packets": len(unique),
        "original_packets_lost": count - received_originals,
        "received_datagrams": len(received), "feedback_from_this_gop": feedback,
        "feedback_ipv4_bytes": 0 if silence else FEEDBACK.size + packet.IPV4_UDP_BYTES,
    }


def choose(controller, state, base_size, copy_size, remaining_gops, budget_mode):
    credit = state["copies_left"]
    required = max(0, credit - 4 * remaining_gops) if budget_mode == "exact" else 0
    feasible = {
        count: base_size + count * copy_size for count in LEVELS
        if required <= count <= credit
    }
    # Fallback is the fixed setting. A 10% placeholder selects its two-copy level.
    feedback = state["prior"]
    decision = controller.choose_protection_level(feasible, base_size + 4 * copy_size,
                                                 .10 if feedback is None else feedback)
    if decision.selected_copies is None:
        raise RuntimeError("Adaptive credit cannot be assigned")
    return decision.selected_copies, {
        "prior_loss_used": feedback, "preferred_copies": decision.preferred_copies,
        "decision": ("startup_or_missing_feedback_" if feedback is None else "") + decision.reason,
    }


def decode(model, recovery, gop, packets, codes, inverse, shape, unpack, device):
    values, valid = packet.decode(gop, packets, codes.numel(), unpack)
    if not torch.equal(values[valid], codes[valid]):
        raise RuntimeError("Transport changed a quantized symbol")
    available = valid[inverse].to(device).reshape(shape)
    levels = values[inverse].to(device, dtype=torch.float32).reshape(shape)
    features = levels * model.quantizer.step_size + model.quantizer.min_value
    features.masked_fill_(~available, 0)
    return reconstruct(model, recovery(features, ~available))


def open_video(runner, path, max_gops, *, start_frame=0):
    path = path.resolve(strict=True)
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video {path}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()
    if frame_count < 4 or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Video must report a valid frame rate and at least four frames: {path}")
    if start_frame < 0 or start_frame + 4 > frame_count:
        raise ValueError(f"No complete GOP at source frame {start_frame}: {path}")
    gops = min((frame_count - start_frame) // 4, max_gops)
    preprocess = importlib.import_module("57_full_frame_preprocessing").frames_to_full_gop
    data = runner.VideoGops(path, range(start_frame, start_frame + 4 * gops, 4), preprocess)
    return data, {
        "kind": "video",
        "path": str(path),
        "reported_source_frames": frame_count,
        "fps": fps,
        "first_source_frame": start_frame,
        "processed_frames": 4 * gops,
        "preprocessing": "aspect-ratio resize and pad to 256x256",
        "psnr_region": "valid resized RGB pixels",
    }


@torch.inference_mode()
def demonstrate(args, model, recovery, data, controller, packing, sockets, out, fps):
    torch.manual_seed(args.seed)
    order, inverse, _, packet_count = packet_layout()
    limit = min(len(data), args.max_gops or len(data))
    if args.smoke:
        limit = min(limit, 8)
    state = {"prior": None, "copies_left": 2 * limit}
    rows = []
    video_path = out / "adaptive_comparison.mp4"
    video = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (768, 294))
    if not video.isOpened():
        raise OSError(f"Cannot create {video_path}")
    try:
        for gop in range(limit):
            sample = data[gop]
            x = sample["video"].to(args.device)
            mask = sample.get("valid_mask")
            if mask is not None:
                mask = mask.to(x.device).expand_as(x)
            latent = model.to_latent(model.spatial_encoder(x))
            q = model.quantizer
            codes = ((latent.clamp(q.min_value, q.max_value) - q.min_value) / q.step_size).round().byte()
            codes = codes.cpu().flatten()[order]
            packets = packet.encode(gop, codes, packing.pack_3bit, compress=False)
            if len(packets) != packet_count or max(map(wire_size, packets)) > 1500:
                raise RuntimeError("Transmission format violates packet count or MTU")
            ranking = rank_packets(codes)
            base_size = sum(map(wire_size, packets))
            copy_size = wire_size(packets[ranking[0]])
            rate = args.loss_profile[len(args.loss_profile) * gop // limit]
            loss = channel_trace(args.seed, gop, packet_count + 4, rate)
            silence = limit // 2 + 1 <= gop <= limit // 2 + 3
            copies, info = choose(controller, state, base_size, copy_size, limit - gop - 1, args.budget_mode)
            results = {}
            pictures = {}
            for mode, replicas in (("fixed", 2), ("adaptive", copies)):
                selection, stats = transact(*sockets, gop, packets, ranking, replicas, loss, silence)
                y = decode(model, recovery, gop, selection, codes, inverse, latent.shape,
                           packing.unpack_3bit, args.device)
                squared = (y - x).square()
                if mask is not None:
                    squared = squared[mask]
                    y = y.masked_fill(~mask, 0)
                mse = squared.mean(dtype=torch.float64).item()
                results[mode] = {**stats, "mse": mse, "psnr_db": -10 * math.log10(max(mse, 1e-12))}
                pictures[mode] = y
            if results["fixed"]["feedback_from_this_gop"] != results["adaptive"]["feedback_from_this_gop"]:
                raise RuntimeError("Strategies received different original-packet feedback")
            state["prior"] = results["adaptive"]["feedback_from_this_gop"]
            state["copies_left"] -= copies
            rows.append({
                "gop": gop, "sequence": sample["sequence"], "start": sample["start"], "nominal_loss": rate,
                "feedback_blocked": silence, "remaining_copy_credit": state["copies_left"],
                "protected_packet_ids": {"fixed": ranking[:2], "adaptive": ranking[:copies]},
                **info, **results,
            })
            titles = ("Reference", "Fixed 2 replicas", f"Adaptive {copies} replicas")
            label = f"GOP {gop:02d}  loss {rate:.0%}  " + ("feedback blocked" if silence else "")
            for frame in range(len(x)):
                video.write(frame_panel(x, pictures["fixed"], pictures["adaptive"], frame, label, titles))
    finally:
        video.release()
    if args.budget_mode == "exact" and state["copies_left"]:
        raise RuntimeError("Equal replica allocation budget was not consumed")
    cap = cv2.VideoCapture(str(video_path))
    try:
        frames = 0
        while cap.grab():
            frames += 1
        if frames != 4 * limit:
            raise RuntimeError(f"Unexpected exported frame count {frames}")
    finally:
        cap.release()
    return rows, video_path


def summarize(rows, psnr, budget_mode):
    report = {}
    for mode in ("fixed", "adaptive"):
        values = [row[mode] for row in rows]
        report[mode] = {
            "gops": len(rows), "psnr_db": psnr(sum(row["mse"] for row in values) / len(values)),
            "gops_ge_27": sum(row["psnr_db"] >= 27 for row in values),
            "copies": sum(row["copies"] for row in values),
            "planned_data_ipv4_bytes": sum(row["planned_ipv4_bytes"] for row in values),
            "feedback_ipv4_bytes": sum(row["feedback_ipv4_bytes"] for row in values),
            "received_udp_payload_bytes": sum(row["received_udp_payload_bytes"] for row in values),
        }
        report[mode]["planned_total_ipv4_bytes"] = (
            report[mode]["planned_data_ipv4_bytes"] + report[mode]["feedback_ipv4_bytes"]
        )
    fixed, adaptive = report["fixed"], report["adaptive"]
    if adaptive["feedback_ipv4_bytes"] != fixed["feedback_ipv4_bytes"]:
        raise RuntimeError("Feedback traffic differs")
    for key in ("copies", "planned_data_ipv4_bytes"):
        if adaptive[key] > fixed[key] or (budget_mode == "exact" and adaptive[key] != fixed[key]):
            raise RuntimeError(f"Budget constraint was violated for {key}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery-checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget-mode", choices=("exact", "cap"), default="exact",
                        help="Exact spends the whole replica budget; cap allows unused credit")
    parser.add_argument("--output-root", type=Path, help="Override the results directory under Conquering outputs")
    parser.add_argument("--video", type=Path, help="Continuous source MP4 instead of REDS test_12x2")
    parser.add_argument("--max-gops", type=int, help="Limit GOPs (default: 120 for MP4, all for REDS)")
    parser.add_argument("--loss-profile", type=float, nargs=4, default=PROFILE, metavar="RATE",
                        help="Burst loss probabilities for four equal phases, each in [0, 1]")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if args.max_gops is not None and args.max_gops < 1:
        parser.error("max-gops must be positive")
    if any(not 0 <= rate <= 1 for rate in args.loss_profile):
        parser.error("loss-profile rates must be between zero and one")
    sys.path[:0] = [str(PROJECT / "tools"), str(PROJECT / "step"),
                    str(PROJECT / "references/ping_transport/hier_video/transmission")]
    runner = importlib.import_module("stage1_codec")
    codec = importlib.import_module("40_residual_full_codec")
    packing = importlib.import_module("35_quantization_methods")
    controller = importlib.import_module("public_protection_control")
    register(runner)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.recovery_checkpoint = checkpoint_path(args.recovery_checkpoint)
    model, recovery, config, epoch = load_models(args.recovery_checkpoint, args.device, codec, runner)
    default_folder = "spatial32_udp_adaptive_video" if args.video else "spatial32_udp_adaptive"
    out = output_directory(args.output_root or OUTPUTS / default_folder)
    out /= datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if args.video:
        limit = args.max_gops or 120
        data, source = open_video(runner, args.video, min(limit, 8) if args.smoke else limit)
    else:
        dataset_type = importlib.import_module("46_reds_multivideo_ablation").DeterministicCropDataset
        path = HERE / "test_12x2"
        data = open_subset(dataset_type, path / "sharp_subset.zip", path / "manifest.json", "val")
        source = {"kind": "reds", "subset": "test_12x2", "fps": 24.0, "psnr_region": "entire RGB crop"}
    try:
        out.mkdir(parents=True)
        print(f"Output {out.resolve()}", flush=True)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender, socket.socket(
            socket.AF_INET, socket.SOCK_DGRAM
        ) as receiver:
            for peer in (sender, receiver):
                peer.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
                peer.bind(("127.0.0.1", 0))
                peer.settimeout(2.0)
            sender.connect(receiver.getsockname())
            receiver.connect(sender.getsockname())
            rows, video = demonstrate(args, model, recovery, data, controller, packing,
                                      (sender, receiver), out, source["fps"])
    finally:
        if not args.video:
            data.close()
    source["processed_frames"] = 4 * len(rows)
    summary = summarize(rows, runner.psnr, args.budget_mode)
    fixed_bytes = summary["fixed"]["planned_total_ipv4_bytes"]
    adaptive_bytes = summary["adaptive"]["planned_total_ipv4_bytes"]
    result = {
        "stage1_checkpoint": config["stage1_checkpoint"],
        "recovery_checkpoint": str(args.recovery_checkpoint.resolve()), "recovery_epoch": epoch,
        "seed": args.seed, "smoke": args.smoke, "comparison_video": str(video.resolve()),
        "source": source,
        "loss_profile": args.loss_profile, "adaptive_levels": LEVELS,
        "budget_mode": args.budget_mode, "unused_copy_credit": rows[-1]["remaining_copy_credit"],
        "planned_wire_saving_pct": 100 * (1 - adaptive_bytes / fixed_bytes),
        "transport": "local IPv4 UDP, burst injection before sending, UDP feedback for previous GOP",
        "comparison": summary, "gops": rows,
    }
    runner.write_json(out / "comparison.json", result)
    for mode, values in summary.items():
        print(f"{mode}: {values['psnr_db']:.3f} dB, >=27 dB {values['gops_ge_27']}/{values['gops']}, "
              f"planned IPv4 bytes={values['planned_data_ipv4_bytes']}", flush=True)
    print("Adaptive copy levels:", [row["adaptive"]["copies"] for row in rows], flush=True)


if __name__ == "__main__":
    main()
