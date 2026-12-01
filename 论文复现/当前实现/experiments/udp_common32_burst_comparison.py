"""Compare equal-payload Common32 codecs on identical localhost UDP burst erasures."""

import argparse
import csv
from datetime import datetime
import importlib
import math
from pathlib import Path
import socket
import sys

import cv2
import torch

from evaluate_6bit_packet_erasure import INTERLEAVE_SEED, load_codec, packet_cases
from evaluate_spatial32_clean import masked_sse, progress
from experiment_paths import HERE, OUTPUTS, PROJECT, output_directory
from spatial32_6bit_stream import pack_codes, unpack_codes
from udp_3bit_wide_loopback import NARROW_CHECKPOINT, WIDE_CHECKPOINT, load_wide_codec
from udp_6bit_common32_loopback import PACKET_COUNT, PACKET_PAYLOAD_BYTES, PAYLOAD_BYTES, transact
from udp_spatial32_adaptive import open_video


RECOVERY_FORMAT = "packed_3bit_wide_recovery_v1"
HARD_WINDOWS = (("01.mp4", 2620), ("02.mp4", 1024), ("03.mp4", 8976))


def packet_layout(bits, device):
    count = PAYLOAD_BYTES * 8 // bits
    symbols_per_packet = PACKET_PAYLOAD_BYTES * 8 // bits
    order = torch.randperm(count, generator=torch.Generator().manual_seed(INTERLEAVE_SEED))
    inverse = order.argsort()
    return order, inverse, (inverse // symbols_per_packet).to(device)


@torch.inference_mode()
def measure_gop(model, bits, layout, packing, sockets, video, valid, cases, transaction_ids, deadline, recovery=None):
    order, inverse, slots = layout
    common, individual, _ = model.encode_features(video)
    levels = torch.cat((common, individual), dim=1).squeeze(0)
    quantizer = model.common_quantizer
    low, step = quantizer.min_value, quantizer.step_size
    codes = ((levels - low) / step).round().to(torch.uint8).cpu().flatten()[order]
    payload = (packing.pack_3bit(codes).numpy().tobytes() if bits == 3 else
               pack_codes(codes.reshape_as(levels)))
    pixels = int(valid.sum().item())
    rows = []
    for pattern, rate, lost in cases:
        raw, missing, transfer = transact(*sockets, next(transaction_ids), payload, lost, deadline)
        if missing != lost.tolist():
            raise RuntimeError("Received packet mask differs from the requested loss trace")
        if bits == 3:
            wire_bytes = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            packed_codes = packing.unpack_3bit(wire_bytes, codes.numel())
        else:
            packed_codes = unpack_codes(raw).flatten()
        symbols = packed_codes[inverse].reshape_as(levels).to(video.device, dtype=levels.dtype) * step + low
        mask = torch.as_tensor(missing, dtype=torch.bool, device=video.device)[slots].reshape_as(levels)
        # A missing packet has sentinel bytes. Apply zero fill in feature space after unpacking.
        if not torch.equal(symbols[~mask], levels[~mask]):
            raise RuntimeError("UDP changed an available feature value")
        received = symbols.masked_fill(mask, 0)
        reconstruction = model.decode_features(received[:1].unsqueeze(0), received[1:].unsqueeze(0))[0]
        row = {"loss_pattern": pattern, "nominal_loss": rate, "lost_packets": sum(missing),
               "pixels": pixels, "sse": masked_sse(reconstruction, video, valid).item(), **transfer}
        if recovery is not None:
            repaired = recovery(received, mask)
            if not torch.equal(repaired[~mask], received[~mask]):
                raise RuntimeError("Recovery changed a received feature")
            restored = model.decode_features(repaired[:1].unsqueeze(0), repaired[1:].unsqueeze(0))[0]
            row["recovered_sse"] = masked_sse(restored, video, valid).item()
            if rate == 0 and row["recovered_sse"] != row["sse"]:
                raise RuntimeError("Recovery changed complete-stream reconstruction")
        rows.append(row)
    return rows


def evaluate(runner, data, models, packing, sockets, args, label, transaction_ids, recovery=None, *, seed=None):
    layouts = {name: packet_layout(bits, args.device) for name, (bits, _) in models.items()}
    seed = args.seed if seed is None else seed
    rows = []
    for index, sample in enumerate(progress(data, f"UDP burst {label}")):
        x = sample["video"].unsqueeze(0).to(args.device)
        valid = sample["valid_mask"].unsqueeze(0).to(args.device).expand_as(x)
        cases = [case for case in packet_cases(seed, index, args.loss_rates) if case[0] != "random"]
        for name, (bits, model) in models.items():
            metrics = measure_gop(model, bits, layouts[name], packing, sockets, x, valid, cases,
                                  transaction_ids, args.deadline, recovery if name == "wide_3bit" else None)
            rows.extend({"model": name, "source_start_frame": int(sample["start"]),
                         "psnr_db": runner.psnr(row["sse"] / row["pixels"]), **row} for row in metrics)
    summary = []
    for rate in (0.0, *args.loss_rates):
        scores = {}
        for name in models:
            group = [row for row in rows if row["model"] == name and row["nominal_loss"] == rate]
            scores[name] = runner.psnr(sum(row["sse"] for row in group) / sum(row["pixels"] for row in group))
        entry = {"video": label, "gops": len(data), "nominal_loss": rate,
                 "actual_loss": round(rate * PACKET_COUNT) / PACKET_COUNT,
                 "narrow_6bit_psnr_db": scores["narrow_6bit"], "wide_3bit_psnr_db": scores["wide_3bit"],
                 "wide_gain_db": scores["wide_3bit"] - scores["narrow_6bit"]}
        if recovery is not None:
            group = [row for row in rows if row["model"] == "wide_3bit" and row["nominal_loss"] == rate]
            recovered = runner.psnr(sum(row["recovered_sse"] for row in group) / sum(row["pixels"] for row in group))
            entry.update(wide_recovered_psnr_db=recovered, recovery_gain_db=recovered - scores["wide_3bit"])
        summary.append(entry)
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=WIDE_CHECKPOINT)
    parser.add_argument("--narrow-checkpoint", type=Path, default=NARROW_CHECKPOINT)
    parser.add_argument("--recovery-checkpoint", type=Path, help="Attach the matching 64-channel wide receiver")
    parser.add_argument("--loss-rates", type=float, nargs="+", default=[.10, .20])
    parser.add_argument("--deadline", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", help="Repeat the experiment with these distinct loss seeds")
    parser.add_argument("--hard-windows", action="store_true", help="Use the three previously identified 96-frame hard windows")
    parser.add_argument("--max-gops", type=int, default=75)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    if min(args.seed, args.max_gops - 1) < 0 or any(not 0 < rate < 1 for rate in args.loss_rates):
        parser.error("Expected nonnegative seed, positive GOP count and loss rates strictly between 0 and 1")
    seeds = args.seeds or [args.seed]
    if min(seeds) < 0 or len(set(seeds)) != len(seeds):
        parser.error("Loss seeds must be nonnegative and distinct")
    if not math.isfinite(args.deadline) or args.deadline <= 0 or len(set(args.loss_rates)) != len(args.loss_rates):
        parser.error("Expected a positive deadline and distinct loss rates")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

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
    recovery = None
    if args.recovery_checkpoint:
        receiver_state = torch.load(args.recovery_checkpoint, map_location="cpu", weights_only=True)
        if (receiver_state.get("format") != RECOVERY_FORMAT
                or receiver_state.get("stage1_sha256") != runner.digest(wide_checkpoint)
                or receiver_state.get("interleave_seed") != INTERLEAVE_SEED):
            parser.error("The receiver must match this wide checkpoint and packet order")
        recovery_type = importlib.import_module("10_branch_recovery").PackedBranchRecovery
        recovery = recovery_type(channels=64).to(args.device).eval().requires_grad_(False)
        recovery.load_state_dict(receiver_state["recovery"], strict=True)
    models = {"narrow_6bit": (6, narrow), "wide_3bit": (3, wide)}
    if args.hard_windows:
        videos = [(PROJECT / "data" / name, start, min(args.max_gops, 24)) for name, start in HARD_WINDOWS]
    else:
        videos = [(PROJECT / "data/03.mp4", 0, min(args.max_gops, 24)),
                  (Path(r"D:\Datasets\Xiph\derf_cif\mobile_cif.y4m"), 0, args.max_gops)]
    for path, _, _ in videos:
        if not path.is_file():
            parser.error(f"Video file missing: {path}")
    folder = "mstvsclike_common32_wide_3bit_udp_hard_windows" if args.hard_windows else "mstvsclike_common32_wide_3bit_udp_burst"
    output = output_directory(args.output_root or OUTPUTS / folder) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output {output}", flush=True)
    report = {"transport": "localhost IPv4 UDP; sender skips selected contiguous packet IDs",
              "decoder": "zero fill for missing feature values", "feature_bytes_per_gop": PAYLOAD_BYTES,
              "packets_per_gop": PACKET_COUNT, "interleave_seed": INTERLEAVE_SEED,
              "wide_checkpoint": str(wide_checkpoint), "narrow_checkpoint": str(narrow_checkpoint), "results": []}
    if len(seeds) == 1:
        report["loss_seed"] = seeds[0]
    else:
        report["loss_seeds"] = seeds
    if recovery is not None:
        report.update(decoder="zero fill and wide mask-aware receiver", recovery_checkpoint=str(args.recovery_checkpoint.resolve()))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        sender.bind(("127.0.0.1", 0))
        receiver.bind(("127.0.0.1", 0))
        sender.connect(receiver.getsockname())
        receiver.connect(sender.getsockname())
        transaction_ids = iter(range(2**32))
        for path, start, limit in videos:
            data, source = open_video(runner, path, limit, start_frame=start)
            for seed in seeds:
                label = path.stem if len(seeds) == 1 else f"{path.stem} seed {seed}"
                rows, summary = evaluate(runner, data, models, packing, (sender, receiver), args,
                                         label, transaction_ids, recovery, seed=seed)
                for row in summary:
                    row["video"] = path.stem
                    if args.hard_windows or len(seeds) > 1:
                        row.update(seed=seed, first_source_frame=start)
                    line = (f"{label}, {row['actual_loss']:.2%} loss: "
                            f"narrow {row['narrow_6bit_psnr_db']:.3f} dB, wide {row['wide_3bit_psnr_db']:.3f} dB")
                    if recovery is not None:
                        line += f", wide recovered {row['wide_recovered_psnr_db']:.3f} dB"
                    print(line, flush=True)
                result_name = path.stem if len(seeds) == 1 else f"{path.stem}_seed_{seed}"
                runner.write_json(output / f"{result_name}.json", {"source": source, "summary": summary, "per_gop": rows})
                report["results"].extend(summary)
                runner.write_json(output / "suite.json", report)
    with (output / "loss_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["results"][0]))
        writer.writeheader()
        writer.writerows(report["results"])


if __name__ == "__main__":
    main()
